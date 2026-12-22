#include "jeff/IR/JeffDialect.h"
#include "jeff/IR/JeffOps.h"

#include <gtest/gtest.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Value.h>
#include <mlir/Interfaces/ControlFlowInterfaces.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>

#include <string>

using namespace mlir;

class WhileOpTest : public ::testing::Test {
  protected:
    MLIRContext ctx;
    ScopedDiagnosticHandler handler{&ctx, [](Diagnostic&) { return success(); }};

    void SetUp() override { ctx.loadDialect<jeff::JeffDialect, func::FuncDialect>(); }
};

// jeff SCF regions are isolated from above: every value used inside a region must come
// from a block argument or be computed locally.
// Tests with carried values pass the loop predicate through as an additional in-value.

// === Valid tests ===

TEST_F(WhileOpTest, NoArgs) {
    const std::string src = R"MLIR(
      func.func @f() {
        jeff.while : () -> () args() {
          %true = jeff.int_const1(true) : i1
          jeff.yield %true : i1
        } args() {
        }
        return
      }
    )MLIR";
    ASSERT_TRUE(parseSourceString<ModuleOp>(src, &ctx));
}

TEST_F(WhileOpTest, WithArgsSingle) {
    const std::string src = R"MLIR(
      func.func @f(%a: i32, %pred: i1) -> i32 {
        %r1, %r2 = jeff.while : (i32, i1) -> (i32, i1) args(%before_a = %a, %before_pred = %pred) {
          jeff.yield %before_pred, %before_a, %before_pred : i1, i32, i1
        } args(%after_a, %after_pred) {
          jeff.yield %after_a, %after_pred : i32, i1
        }
        return %r1 : i32
      }
    )MLIR";
    ASSERT_TRUE(parseSourceString<ModuleOp>(src, &ctx));
}

TEST_F(WhileOpTest, WithArgsMultiple) {
    const std::string src = R"MLIR(
      func.func @f(%a: i32, %b: i64, %pred: i1) -> (i32, i64) {
        %r1, %r2 = jeff.while : (i32, i64, i1) -> (i32, i64) args(%before_a = %a, %before_b = %b, %before_pred = %pred) {
          jeff.yield %before_pred, %before_a, %before_b: i1, i32, i64
        } args(%after_a, %after_b) {
          %true = jeff.int_const1(true) : i1
          jeff.yield %after_a, %after_b, %true : i32, i64, i1
        }
        return %r1, %r2 : i32, i64
      }
    )MLIR";
    auto module = parseSourceString<ModuleOp>(src, &ctx);
    ASSERT_TRUE(module);
    auto op = cast<jeff::WhileOp>(module->lookupSymbol<func::FuncOp>("f").front().front());
    RegionBranchInverseSuccessorMapping sources;
    cast<RegionBranchOpInterface>(op.getOperation()).getSuccessorInputOperandMapping(sources);
    auto* condition = op.getBefore().front().getTerminator();
    auto* backedge = op.getAfter().front().getTerminator();
    EXPECT_EQ(sources[op.getAfter().getArgument(0)],
              SmallVector<OpOperand*>{&condition->getOpOperand(1)});
    EXPECT_EQ(sources[op.getResult(1)], SmallVector<OpOperand*>{&condition->getOpOperand(2)});
    auto& predicate = sources[op.getBefore().getArgument(2)];
    EXPECT_TRUE(llvm::is_contained(predicate, &op.getInValuesMutable()[2]));
    EXPECT_TRUE(llvm::is_contained(predicate, &backedge->getOpOperand(2)));
}

TEST_F(WhileOpTest, Nested) {
    const std::string src = R"MLIR(
      func.func @f(%a: i32, %pred: i1) -> i32 {
        %r1, %r2 = jeff.while : (i32, i1) -> (i32, i1) args(%outer_before_a = %a, %outer_before_pred = %pred) {
          jeff.yield %outer_before_pred, %outer_before_a, %outer_before_pred : i1, i32, i1
        } args(%outer_after_a, %outer_after_pred) {
          %s1, %s2 = jeff.while : (i32, i1) -> (i32, i1) args(%inner_before_a = %outer_after_a, %inner_before_pred = %outer_after_pred) {
            jeff.yield %inner_before_pred, %inner_before_a, %inner_before_pred : i1, i32, i1
          } args(%inner_after_a, %inner_after_pred) {
            jeff.yield %inner_after_a, %inner_after_pred : i32, i1
          }
          jeff.yield %s1, %s2 : i32, i1
        }
        return %r1 : i32
      }
    )MLIR";
    ASSERT_TRUE(parseSourceString<ModuleOp>(src, &ctx));
}

// `WhileOp::print` elides the empty yield for the body when there are no in-values,
// but bare `jeff.yield` is still valid input. It can come from `YieldOp`'s own printer,
// generic-form output (`-mlir-print-op-generic`), or handwritten MLIR.
// The parser must accept this shape.
TEST_F(WhileOpTest, ExplicitEmptyBodyYield) {
    const std::string src = R"MLIR(
      func.func @f() {
        jeff.while : () -> () args() {
          %true = jeff.int_const1(true) : i1
          jeff.yield %true : i1
        } args() {
          jeff.yield
        }
        return
      }
    )MLIR";
    ASSERT_TRUE(parseSourceString<ModuleOp>(src, &ctx));
}

// Parse → print → parse → print, then assert idempotent.
// The first round normalizes (whitespace, SSA names).
// The second round must be a no-op.
TEST_F(WhileOpTest, RoundTripIdempotent) {
    const std::string src = R"MLIR(
      func.func @f(%a: i32, %b: i64, %pred: i1) -> (i32, i64) {
        %r1, %r2 = jeff.while : (i32, i64, i1) -> (i32, i64) args(%before_a = %a, %before_b = %b, %before_pred = %pred) {
          jeff.yield %before_pred, %before_a, %before_b : i1, i32, i64
        } args(%after_a, %after_b) {
          %true = jeff.int_const1(true) : i1
          jeff.yield %after_a, %after_b, %true : i32, i64, i1
        }
        return %r1, %r2 : i32, i64
      }
    )MLIR";

    const auto module1 = parseSourceString<ModuleOp>(src, &ctx);
    ASSERT_TRUE(module1);
    std::string printed1;
    llvm::raw_string_ostream(printed1) << *module1;

    const auto module2 = parseSourceString<ModuleOp>(printed1, &ctx);
    ASSERT_TRUE(module2);
    std::string printed2;
    llvm::raw_string_ostream(printed2) << *module2;

    EXPECT_EQ(printed1, printed2);
}

// === Invalid syntax tests (parse-level) ===

// Missing `args`.
TEST_F(WhileOpTest, InvalidMissingArgs) {
    const std::string src = R"MLIR(
      func.func @f(%a: i32, %pred: i1) {
        jeff.while : (i32, i1) -> (i32, i1) (%before_a = %a, %before_pred = %pred) {
          jeff.yield %before_pred, %before_a, %before_pred : i1, i32, i1
        } args(%after_a, %after_pred) {
          jeff.yield %after_a, %after_pred : i32, i1
        }
        return
      }
    )MLIR";
    ASSERT_FALSE(parseSourceString<ModuleOp>(src, &ctx));
}

// Missing types.
TEST_F(WhileOpTest, InvalidMissingTypes) {
    const std::string src = R"MLIR(
      func.func @f(%a: i32, %pred: i1) {
        jeff.while args(%before_a = %a, %before_pred = %pred) {
          jeff.yield %before_pred, %before_a, %before_pred : i1, i32, i1
        } args(%after_a, %after_pred) {
          jeff.yield %after_a, %after_pred : i32, i1
        }
        return
      }
    )MLIR";
    ASSERT_FALSE(parseSourceString<ModuleOp>(src, &ctx));
}

TEST_F(WhileOpTest, RejectsSurplusBeforeYield) {
    EXPECT_FALSE(parseSourceString<ModuleOp>(R"MLIR(
      func.func @f() {
        jeff.while : () -> () args() {
          %p = jeff.int_const1(true) : i1
          jeff.yield %p, %p : i1, i1
        } args() {}
        return
      }
    )MLIR",
                                             &ctx));
}

TEST_F(WhileOpTest, RejectsSurplusAfterYield) {
    EXPECT_FALSE(parseSourceString<ModuleOp>(R"MLIR(
      func.func @f() {
        jeff.while : () -> () args() {
          %p = jeff.int_const1(true) : i1
          jeff.yield %p : i1
        } args() {
          %v = jeff.int_const1(true) : i1
          jeff.yield %v : i1
        }
        return
      }
    )MLIR",
                                             &ctx));
}

TEST_F(WhileOpTest, RejectsWrongConditionType) {
    EXPECT_FALSE(parseSourceString<ModuleOp>(R"MLIR(
      func.func @f() {
        jeff.while : () -> () args() {
          %v = jeff.int_const32(1) : i32
          jeff.yield %v : i32
        } args() {}
        return
      }
    )MLIR",
                                             &ctx));
}
