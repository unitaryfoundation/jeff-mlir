#include "op_test.hpp"

#include <gtest/gtest.h>

namespace mlir::jeff {
namespace {

using ArrayOpTest = OpTest;

TEST_F(ArrayOpTest, RoundTripsEmptyAndDynamicArrays) {
    checkRoundTrip(wrapInFunction("%x: f32", R"(
      %a = jeff.int_array_const8([1, 2]) : tensor<?xi8>
      %b = jeff.float_array_create %x : f32 -> tensor<?xf32>
      %c = jeff.int_array_create -> tensor<0xi8>
      %d = jeff.float_array_create -> tensor<0xf32>)"));
}

TEST_F(ArrayOpTest, RejectsMismatchedLengthsAndElementTypes) {
    checkVerifyFailure("", "%a = jeff.int_array_const8([1, 2]) : tensor<3xi8>");
    checkVerifyFailure("", "%a = jeff.float_array_const32([1.0]) : tensor<2xf32>");
    checkVerifyFailure("%x: i8", "%a = jeff.int_array_create %x : i8 -> tensor<2xi8>");
    checkVerifyFailure("%x: i8, %y: i16",
                       "%a = jeff.int_array_create %x, %y : i8, i16 -> tensor<2xi8>");
    checkVerifyFailure("%x: f32", "%a = jeff.float_array_create %x : f32 -> tensor<?xf64>");
}

} // namespace
} // namespace mlir::jeff
