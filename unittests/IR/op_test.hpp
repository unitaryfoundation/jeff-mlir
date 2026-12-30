#pragma once

#include "jeff/IR/JeffDialect.h"

#include <gtest/gtest.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/Twine.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/AsmState.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Interfaces/ControlFlowInterfaces.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>

#include <string>

namespace mlir::jeff {

class OpTest : public ::testing::Test {
  protected:
    MLIRContext context;

    void SetUp() override { context.loadDialect<JeffDialect, func::FuncDialect>(); }

    OwningOpRef<ModuleOp> parse(StringRef source, bool verifyAfterParse = true) {
        return parseSourceString<ModuleOp>(source, ParserConfig(&context, verifyAfterParse));
    }

    void checkRoundTrip(StringRef source) {
        SCOPED_TRACE(source.str());
        auto moduleOp = parse(source);
        ASSERT_TRUE(moduleOp);
        std::string printed;
        llvm::raw_string_ostream(printed) << *moduleOp;

        auto reparsed = parse(printed);
        ASSERT_TRUE(reparsed) << printed;
        std::string reprinted;
        llvm::raw_string_ostream(reprinted) << *reparsed;
        EXPECT_EQ(printed, reprinted);
    }

    static std::string wrapInFunction(StringRef args, StringRef body) {
        return ("func.func @f(" + args + ") {\n" + body + "\nreturn\n}").str();
    }

    void checkParseFailure(StringRef args, StringRef body) {
        ScopedDiagnosticHandler handler(&context, [](Diagnostic&) { return success(); });
        auto source = wrapInFunction(args, body);
        EXPECT_FALSE(parse(source, /*verifyAfterParse=*/false)) << source;
    }

    void checkVerifyFailure(StringRef args, StringRef body) {
        auto source = wrapInFunction(args, body);
        SCOPED_TRACE(source);
        auto moduleOp = parse(source, /*verifyAfterParse=*/false);
        ASSERT_TRUE(moduleOp);
        ScopedDiagnosticHandler handler(&context, [](Diagnostic&) { return success(); });
        EXPECT_TRUE(failed(verify(*moduleOp)));
    }

    static RegionBranchInverseSuccessorMapping getSources(RegionBranchOpInterface op) {
        RegionBranchInverseSuccessorMapping sources;
        op.getSuccessorInputOperandMapping(sources);
        return sources;
    }
};

} // namespace mlir::jeff
