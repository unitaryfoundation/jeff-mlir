#include "jeff/IR/JeffOps.h"
#include "op_test.hpp"

#include <gtest/gtest.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Value.h>
#include <mlir/Support/LLVM.h>

namespace mlir::jeff {
namespace {

using ForOpTest = OpTest;

constexpr llvm::StringLiteral TWO_RESULTS = R"(
    func.func @f(%lo: i32, %hi: i32, %s: i32, %a: i32, %b: i64) -> (i32, i64) {
      %r1, %r2 = jeff.for %i = %lo to %hi step %s args(%x = %a, %y = %b) -> (i32, i64) : i32 {
        jeff.yield %x, %y : i32, i64
      }
      return %r1, %r2 : i32, i64
    })";

TEST_F(ForOpTest, RoundTripsEmptyBody) {
    checkRoundTrip(R"(
      func.func @f(%lo: i32, %hi: i32, %s: i32, %n: i64) {
        jeff.for %i = %lo to %hi step %s : i32 {}
        jeff.for %i = %lo to %hi step %s : i32 { jeff.yield }
        jeff.for %i = %n to %n step %n : i64 { jeff.yield }
        return
      })");
}

TEST_F(ForOpTest, RoundTripsCarriedValues) {
    checkRoundTrip(R"(
      func.func @f(%lo: i32, %hi: i32, %s: i32, %init: i32) -> i32 {
        %r = jeff.for %i = %lo to %hi step %s args(%acc = %init) -> (i32) : i32 {
          jeff.yield %acc : i32
        }
        return %r : i32
      })");
    checkRoundTrip(TWO_RESULTS);
}

TEST_F(ForOpTest, RoundTripsNestedLoops) {
    checkRoundTrip(R"(
      func.func @f(%lo: i32, %hi: i32, %s: i32) -> (i32, i32, i32) {
        %a, %b, %c = jeff.for %i = %lo to %hi step %s
            args(%x = %lo, %y = %hi, %z = %s) -> (i32, i32, i32) : i32 {
          jeff.for %j = %x to %y step %z : i32 {}
          jeff.yield %x, %y, %z : i32, i32, i32
        }
        return %a, %b, %c : i32, i32, i32
      })");
}

TEST_F(ForOpTest, RejectsMalformedHeaders) {
    constexpr llvm::StringLiteral bounds = "%lo: i32, %hi: i32, %s: i32";
    checkParseFailure(bounds, "jeff.for %i %lo to %hi step %s : i32 {}");
    checkParseFailure(bounds, "jeff.for %i = %lo %hi step %s : i32 {}");
    checkParseFailure(bounds, "jeff.for %i = %lo to %hi step %s {}");
    checkParseFailure("%lo: i32, %hi: i32, %s: i32, %init: i32",
                      "jeff.for %i = %lo to %hi step %s args(%a = %init) : i32 {}");
    checkParseFailure(bounds, R"(
      jeff.for %i = %lo to %hi step %s args(%a = %lo, %b = %hi) -> (i32) : i32 {
        jeff.yield %a : i32
      })");
}

TEST_F(ForOpTest, RejectsMismatchedBoundTypes) {
    constexpr llvm::StringLiteral loop = "jeff.for %i = %lo to %hi step %s : i32 {}";
    checkParseFailure("%lo: i32, %hi: i64, %s: i32", loop);
    checkParseFailure("%lo: i32, %hi: i32, %s: i64", loop);
}

TEST_F(ForOpTest, RejectsMismatchedBoundTypesInGenericForm) {
    // Generic syntax bypasses the custom parser's operand type checks.
    checkVerifyFailure("%lo: i32, %hi: i64, %s: i32", R"(
      "jeff.for"(%lo, %hi, %s) ({
      ^bb0(%i: i32): "jeff.yield"() : () -> ()
      }) : (i32, i64, i32) -> ())");
    checkVerifyFailure("%lo: i32, %hi: i32, %s: i64", R"(
      "jeff.for"(%lo, %hi, %s) ({
      ^bb0(%i: i32): "jeff.yield"() : () -> ()
      }) : (i32, i32, i64) -> ())");
}

TEST_F(ForOpTest, RejectsUnsupportedTypes) {
    checkVerifyFailure("%n: index", "jeff.for %i = %n to %n step %n : index {}");
    checkVerifyFailure("%n: f32", "jeff.for %i = %n to %n step %n : f32 {}");
}

TEST_F(ForOpTest, RejectsSurplusBodyYield) {
    checkVerifyFailure("%n: i32", "jeff.for %i = %n to %n step %n : i32 { jeff.yield %i : i32 }");
}

TEST_F(ForOpTest, ForwardsInitialValuesAndYields) {
    auto moduleOp = parse(TWO_RESULTS);
    ASSERT_TRUE(moduleOp);
    auto op = cast<ForOp>(moduleOp->lookupSymbol<func::FuncOp>("f").front().front());
    auto sources = getSources(op);
    auto& body = op.getBody();
    auto* yield = body.front().getTerminator();
    EXPECT_FALSE(sources.contains(body.getArgument(0)));
    for (auto [i, result] : llvm::enumerate(op.getResults())) {
        SCOPED_TRACE(i);
        for (Value input : {Value(body.getArgument(i + 1)), Value(result)}) {
            EXPECT_EQ(sources[input].size(), 2U);
            EXPECT_TRUE(llvm::is_contained(sources[input], &op.getInValuesMutable()[i]));
            EXPECT_TRUE(llvm::is_contained(sources[input], &yield->getOpOperand(i)));
        }
    }
}

} // namespace
} // namespace mlir::jeff
