#include "jeff/IR/JeffOps.h"
#include "op_test.hpp"

#include <gtest/gtest.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Value.h>
#include <mlir/Support/LLVM.h>

namespace mlir::jeff {
namespace {

using WhileOpTest = OpTest;

constexpr llvm::StringLiteral TWO_RESULTS = R"(
    func.func @f(%a: i32, %b: i64, %pred: i1) -> (i32, i64) {
      %r1, %r2 = jeff.while : (i32, i64, i1) -> (i32, i64) args(%x = %a, %y = %b, %p = %pred) {
        jeff.yield %p, %x, %y : i1, i32, i64
      } args(%u, %v) {
        %true = jeff.int_const1(true) : i1
        jeff.yield %u, %v, %true : i32, i64, i1
      }
      return %r1, %r2 : i32, i64
    })";

TEST_F(WhileOpTest, RoundTripsEmptyBody) {
    checkRoundTrip(R"(
      func.func @f() {
        jeff.while : () -> () args() {
          %p = jeff.int_const1(true) : i1
          jeff.yield %p : i1
        } args() {}
        jeff.while : () -> () args() {
          %p = jeff.int_const1(true) : i1
          jeff.yield %p : i1
        } args() { jeff.yield }
        return
      })");
}

TEST_F(WhileOpTest, RoundTripsCarriedValues) {
    checkRoundTrip(R"(
      func.func @f(%a: i32, %pred: i1) -> i32 {
        %r1, %r2 = jeff.while : (i32, i1) -> (i32, i1) args(%x = %a, %p = %pred) {
          jeff.yield %p, %x, %p : i1, i32, i1
        } args(%y, %q) { jeff.yield %y, %q : i32, i1 }
        return %r1 : i32
      })");
    checkRoundTrip(TWO_RESULTS);
}

TEST_F(WhileOpTest, RoundTripsNestedLoops) {
    checkRoundTrip(R"(
      func.func @f(%a: i32, %pred: i1) -> i32 {
        %r1, %r2 = jeff.while : (i32, i1) -> (i32, i1) args(%x = %a, %p = %pred) {
          jeff.yield %p, %x, %p : i1, i32, i1
        } args(%y, %q) {
          %s1, %s2 = jeff.while : (i32, i1) -> (i32, i1) args(%u = %y, %c = %q) {
            jeff.yield %c, %u, %c : i1, i32, i1
          } args(%v, %d) { jeff.yield %v, %d : i32, i1 }
          jeff.yield %s1, %s2 : i32, i1
        }
        return %r1 : i32
      })");
}

TEST_F(WhileOpTest, RejectsMalformedHeaders) {
    checkParseFailure("", "jeff.while : () -> () () {} args() {}");
    checkParseFailure("", "jeff.while args() {} args() {}");
}

TEST_F(WhileOpTest, RejectsSurplusBeforeYield) {
    checkVerifyFailure("", R"(
      jeff.while : () -> () args() {
        %p = jeff.int_const1(true) : i1
        jeff.yield %p, %p : i1, i1
      } args() {})");
}

TEST_F(WhileOpTest, RejectsSurplusAfterYield) {
    checkVerifyFailure("", R"(
      jeff.while : () -> () args() {
        %p = jeff.int_const1(true) : i1
        jeff.yield %p : i1
      } args() {
        %v = jeff.int_const1(true) : i1
        jeff.yield %v : i1
      })");
}

TEST_F(WhileOpTest, RejectsWrongConditionType) {
    checkVerifyFailure("", R"(
      jeff.while : () -> () args() {
        %v = jeff.int_const32(1) : i32
        jeff.yield %v : i32
      } args() {})");
}

TEST_F(WhileOpTest, ForwardsValuesAndSkipsCondition) {
    auto moduleOp = parse(TWO_RESULTS);
    ASSERT_TRUE(moduleOp);
    auto op = cast<WhileOp>(moduleOp->lookupSymbol<func::FuncOp>("f").front().front());
    auto sources = getSources(op);
    auto* condition = op.getBefore().front().getTerminator();
    auto* backedge = op.getAfter().front().getTerminator();
    for (auto [i, result] : llvm::enumerate(op.getResults())) {
        SCOPED_TRACE(i);
        const SmallVector<OpOperand*> expected{&condition->getOpOperand(i + 1)};
        EXPECT_EQ(sources[op.getAfter().getArgument(i)], expected);
        EXPECT_EQ(sources[result], expected);
    }
    auto& predicate = sources[op.getBefore().getArgument(2)];
    EXPECT_EQ(predicate.size(), 2U);
    EXPECT_TRUE(llvm::is_contained(predicate, &op.getInValuesMutable()[2]));
    EXPECT_TRUE(llvm::is_contained(predicate, &backedge->getOpOperand(2)));
}

} // namespace
} // namespace mlir::jeff
