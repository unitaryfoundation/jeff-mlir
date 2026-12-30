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

using SwitchOpTest = OpTest;

constexpr llvm::StringLiteral SINGLE_RESULT = R"(
    func.func @f(%sel: i32, %a: i32, %b: i64, %p: i1) -> i1 {
      %r = jeff.switch (%sel, %a, %b, %p) : (i32, i32, i64, i1) -> (i1)
      case 0 args(%x, %y, %q) { jeff.yield %q : i1 }
      default args(%x, %y, %q) { jeff.yield %q : i1 }
      return %r : i1
    })";

TEST_F(SwitchOpTest, RoundTripsOptionalBranches) {
    checkRoundTrip(R"(
      func.func @f(%s: i32, %a: i32) -> (i32, i32) {
        jeff.switch (%s) : (i32) -> ()
        jeff.switch (%s) : (i32) -> ()
        case 0 args() {}
        case 1 args() {}
        default args() {}
        %r1 = jeff.switch (%s, %a) : (i32, i32) -> (i32)
        case 0 args(%x) { jeff.yield %x : i32 }
        case 1 args(%x) { jeff.yield %x : i32 }
        %r2 = jeff.switch (%s, %a) : (i32, i32) -> (i32)
        default args(%x) { jeff.yield %x : i32 }
        return %r1, %r2 : i32, i32
      })");
}

TEST_F(SwitchOpTest, RoundTripsInputsAndResults) {
    checkRoundTrip(SINGLE_RESULT);
    checkRoundTrip(R"(
      func.func @f(%s: i32, %a: i32, %b: i64) -> (i32, i64) {
        %r1, %r2 = jeff.switch (%s, %a, %b) : (i32, i32, i64) -> (i32, i64)
        case 0 args(%x, %y) { jeff.yield %x, %y : i32, i64 }
        case 1 args(%x, %y) { jeff.yield %x, %y : i32, i64 }
        default args(%x, %y) { jeff.yield %x, %y : i32, i64 }
        return %r1, %r2 : i32, i64
      })");
}

TEST_F(SwitchOpTest, RoundTripsNestedSwitches) {
    checkRoundTrip(R"(
      func.func @f(%sel: i32, %a: i32) -> i32 {
        %r = jeff.switch (%sel, %sel, %a) : (i32, i32, i32) -> (i32)
        case 0 args(%s, %x) {
          %v = jeff.switch (%s, %x) : (i32, i32) -> (i32)
          case 0 args(%y) { jeff.yield %y : i32 }
          default args(%y) { jeff.yield %y : i32 }
          jeff.yield %v : i32
        }
        default args(%x, %y) { jeff.yield %y : i32 }
        return %r : i32
      })");
}

TEST_F(SwitchOpTest, RejectsInvalidCaseLabels) {
    checkParseFailure("%s: i32", "jeff.switch (%s) : (i32) -> () case 1 args() {}");
    checkParseFailure("%s: i32",
                      "jeff.switch (%s) : (i32) -> () case 0 args() {} case 2 args() {}");
}

TEST_F(SwitchOpTest, RejectsMalformedArguments) {
    checkParseFailure("%s: i32, %a: i32", "jeff.switch (%s, %a) : (i32, i32) -> () case 0 (%x) {}");
    checkParseFailure("%s: i32, %a: i32",
                      "jeff.switch (%s, %a) : (i32, i32) -> () case 0 args() {}");
    checkParseFailure("%s: i32, %a: i32", "jeff.switch (%s, %a) : (i32) -> () case 0 args(%x) {}");
}

TEST_F(SwitchOpTest, RejectsUnsupportedSelectors) {
    checkVerifyFailure("%s: index", "jeff.switch (%s) : (index) -> ()");
    checkVerifyFailure("%s: f32", "jeff.switch (%s) : (f32) -> ()");
}

TEST_F(SwitchOpTest, RejectsMismatchedYields) {
    checkVerifyFailure("%s: i32, %a: i32", R"(
      %r = jeff.switch (%s, %a) : (i32, i32) -> (i32)
      case 0 args(%x) { jeff.yield }
      default args(%x) { jeff.yield %x : i32 })");
    checkVerifyFailure("%s: i32, %a: i32, %b: i64", R"(
      %r = jeff.switch (%s, %a, %b) : (i32, i32, i64) -> (i32)
      case 0 args(%x, %y) { jeff.yield %y : i64 }
      default args(%x, %y) { jeff.yield %x : i32 })");
}

TEST_F(SwitchOpTest, RejectsMismatchedYieldInUnreachableDefault) {
    checkVerifyFailure("%s: i1, %a: i32, %b: i64", R"(
      %r = jeff.switch (%s, %a, %b) : (i1, i32, i64) -> (i32)
      case 0 args(%x, %y) { jeff.yield %x : i32 }
      case 1 args(%x, %y) { jeff.yield %x : i32 }
      default args(%x, %y) { jeff.yield %y : i64 })");
}

TEST_F(SwitchOpTest, ForwardsInputsAndBranchYields) {
    auto moduleOp = parse(SINGLE_RESULT);
    ASSERT_TRUE(moduleOp);
    auto op = cast<SwitchOp>(moduleOp->lookupSymbol<func::FuncOp>("f").front().front());
    auto sources = getSources(op);
    EXPECT_EQ(sources[op.getResult(0)].size(), 2U);
    for (auto& region : op->getRegions()) {
        EXPECT_EQ(sources[region.getArgument(2)],
                  SmallVector<OpOperand*>{&op.getInValuesMutable()[2]});
        EXPECT_TRUE(llvm::is_contained(sources[op.getResult(0)],
                                       &region.front().getTerminator()->getOpOperand(0)));
    }
}

TEST_F(SwitchOpTest, ExhaustiveCasesExcludeDefault) {
    auto moduleOp = parse(R"(
      func.func @f(%s: i1, %a: i32) -> i32 {
        %r = jeff.switch (%s, %a) : (i1, i32) -> (i32)
        case 0 args(%x) { jeff.yield %x : i32 }
        case 1 args(%x) { jeff.yield %x : i32 }
        default args(%x) { jeff.yield %x : i32 }
        return %r : i32
      })");
    ASSERT_TRUE(moduleOp);
    auto op = cast<SwitchOp>(moduleOp->lookupSymbol<func::FuncOp>("f").front().front());
    auto sources = getSources(op);
    EXPECT_FALSE(sources.contains(op.getDefault().getArgument(0)));
    EXPECT_EQ(sources[op.getResult(0)].size(), 2U);
    for (auto& branch : op.getBranches()) {
        EXPECT_TRUE(llvm::is_contained(sources[op.getResult(0)],
                                       &branch.front().getTerminator()->getOpOperand(0)));
    }
}

} // namespace
} // namespace mlir::jeff
