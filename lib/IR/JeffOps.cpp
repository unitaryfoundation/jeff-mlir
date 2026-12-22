// Copyright 2025 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "jeff/IR/JeffOps.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/MathExtras.h>
#include <mlir/IR/Block.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/OpDefinition.h>
#include <mlir/IR/OpImplementation.h>
#include <mlir/IR/OperationSupport.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/ValueRange.h>
#include <mlir/Interfaces/ControlFlowInterfaces.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>

#include <cassert>
#include <cstdint>

using namespace mlir;
using namespace mlir::jeff;

//===----------------------------------------------------------------------===//
// jeff op definitions.
//===----------------------------------------------------------------------===//

#include "jeff/IR/JeffEnums.cpp.inc"
#define GET_OP_CLASSES
#include "jeff/IR/JeffOps.cpp.inc"

namespace {

/**
 * @brief Converts an xor operation to a not operation if possible.
 */
struct XorToNot final : OpRewritePattern<IntBinaryOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(IntBinaryOp op, PatternRewriter& rewriter) const override {
        if (op.getOp() != IntBinaryOperation::_xor) {
            return failure();
        }
        auto* definingOp = op.getB().getDefiningOp();
        if (definingOp == nullptr) {
            return failure();
        }
        return llvm::TypeSwitch<Operation*, LogicalResult>(definingOp)
            .Case<IntConst1Op>([&](IntConst1Op b) {
                if (!b.getVal()) {
                    return failure();
                }
                rewriter.replaceOpWithNewOp<IntUnaryOp>(op, op.getA(), IntUnaryOperation::_not);
                if (b->use_empty()) {
                    rewriter.eraseOp(b);
                }
                return success();
            })
            .Case<IntConst8Op>([&](IntConst8Op b) {
                if (b.getVal() != 0xFF) {
                    return failure();
                }
                rewriter.replaceOpWithNewOp<IntUnaryOp>(op, op.getA(), IntUnaryOperation::_not);
                if (b->use_empty()) {
                    rewriter.eraseOp(b);
                }
                return success();
            })
            .Case<IntConst16Op>([&](IntConst16Op b) {
                if (b.getVal() != 0xFFFF) {
                    return failure();
                }
                rewriter.replaceOpWithNewOp<IntUnaryOp>(op, op.getA(), IntUnaryOperation::_not);
                if (b->use_empty()) {
                    rewriter.eraseOp(b);
                }
                return success();
            })
            .Case<IntConst32Op>([&](IntConst32Op b) {
                if (b.getVal() != 0xFFFFFFFF) {
                    return failure();
                }
                rewriter.replaceOpWithNewOp<IntUnaryOp>(op, op.getA(), IntUnaryOperation::_not);
                if (b->use_empty()) {
                    rewriter.eraseOp(b);
                }
                return success();
            })
            .Case<IntConst64Op>([&](IntConst64Op b) {
                if (b.getVal() != 0xFFFFFFFFFFFFFFFF) {
                    return failure();
                }
                rewriter.replaceOpWithNewOp<IntUnaryOp>(op, op.getA(), IntUnaryOperation::_not);
                if (b->use_empty()) {
                    rewriter.eraseOp(b);
                }
                return success();
            })
            .Default([&](auto) { return failure(); });
    }
};

// Adapted from
// https://github.com/llvm/llvm-project/blob/a58268a77cdbfeb0b71f3e76d169ddd7edf7a4df/mlir/lib/Dialect/SCF/IR/SCF.cpp#L480
void printInitializationList(OpAsmPrinter& p, Block::BlockArgListType blocksArgs,
                             ValueRange initializers, llvm::StringRef prefix = "") {
    assert(blocksArgs.size() == initializers.size() &&
           "expected same length of arguments and initializers");

    p << prefix << '(';
    llvm::interleaveComma(llvm::zip(blocksArgs, initializers), p,
                          [&](auto it) { p << std::get<0>(it) << " = " << std::get<1>(it); });
    p << ")";
}

} // namespace

void IntBinaryOp::getCanonicalizationPatterns(RewritePatternSet& results, MLIRContext* context) {
    results.add<XorToNot>(context);
}

void SwitchOp::print(OpAsmPrinter& p) {
    // The op's operand list is `selection` followed by `in_values`, in that
    // order, so we can stream both together.
    auto operands = (*this)->getOperands();
    auto resultTypes = getResultTypes();

    // Header: `(%sel, %a, %b) : (i32, T_in...) -> (T_out...)`.
    p << " (";
    llvm::interleaveComma(operands, p);
    p << ") : (";
    llvm::interleaveComma(operands.getTypes(), p);
    p << ") -> (" << resultTypes << ")";

    auto printRegionWithArgs = [&](Region& region) {
        p << " args(";
        llvm::interleaveComma(region.getArguments(), p);
        p << ") ";
        p.printRegion(region, /*printEntryBlockArgs=*/false,
                      /*printBlockTerminators=*/!resultTypes.empty());
    };

    for (auto [i, branch] : llvm::enumerate(getBranches())) {
        p.printNewline();
        p << "case " << i;
        printRegionWithArgs(branch);
    }

    auto& defaultRegion = getDefault();
    if (!defaultRegion.empty()) {
        p.printNewline();
        p << "default";
        printRegionWithArgs(defaultRegion);
    }

    p.printOptionalAttrDict((*this)->getAttrs());
}

ParseResult SwitchOp::parse(OpAsmParser& parser, OperationState& result) {
    auto& builder = parser.getBuilder();

    // The op declares `$default` first and `$branches` after,
    // so the default region must occupy index 0.
    // Pre-allocate it; populate later if present.
    auto* defaultRegion = result.addRegion();

    // Parse `(%sel, %a, %b)` — selector first, then in-values.
    llvm::SmallVector<OpAsmParser::UnresolvedOperand> operands;
    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() {
            return parser.parseOperand(operands.emplace_back());
        })) {
        return failure();
    }
    if (operands.empty()) {
        return parser.emitError(parser.getNameLoc(), "expected at least the selector operand");
    }

    // Parse `: (T_sel, T_in...)` — operand types, in the same order.
    llvm::SmallVector<Type> operandTypes;
    if (parser.parseColon() || parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() {
            return parser.parseType(operandTypes.emplace_back());
        })) {
        return failure();
    }
    if (operandTypes.size() != operands.size()) {
        return parser.emitError(parser.getNameLoc())
               << "expected " << operands.size() << " operand types but got "
               << operandTypes.size();
    }

    // Parse `-> (T_out...)` — result types, independent of operand types.
    llvm::SmallVector<Type> resultTypes;
    if (parser.parseArrow() || parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() {
            return parser.parseType(resultTypes.emplace_back());
        })) {
        return failure();
    }

    if (parser.resolveOperands(operands, operandTypes, parser.getCurrentLocation(),
                               result.operands)) {
        return failure();
    }

    // In-value types are everything after the selector.
    auto inValueTypes = llvm::ArrayRef<Type>(operandTypes).drop_front(1);

    // Helper that parses `args(%x, %y) { ... }` into a region.
    auto parseRegionWithArgs = [&](Region& region) -> ParseResult {
        llvm::SmallVector<OpAsmParser::Argument> regionArgs;
        if (parser.parseKeyword("args") ||
            parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() {
                return parser.parseArgument(regionArgs.emplace_back());
            })) {
            return failure();
        }
        if (regionArgs.size() != inValueTypes.size()) {
            return parser.emitError(parser.getNameLoc())
                   << "expected " << inValueTypes.size() << " region arguments but got "
                   << regionArgs.size();
        }
        for (auto [arg, ty] : llvm::zip_equal(regionArgs, inValueTypes)) {
            arg.type = ty;
        }
        if (parser.parseRegion(region, regionArgs)) {
            return failure();
        }
        SwitchOp::ensureTerminator(region, builder, result.location);
        return success();
    };

    // Parse `case N args(...) { ... }` while the keyword is present.
    // Case labels are positional; require them to be 0, 1, 2, ...
    // so that print-then-parse round-trips faithfully.
    int64_t expectedCase = 0;
    while (succeeded(parser.parseOptionalKeyword("case"))) {
        int64_t caseValue = 0;
        if (parser.parseInteger(caseValue)) {
            return failure();
        }
        if (caseValue != expectedCase) {
            return parser.emitError(parser.getNameLoc())
                   << "expected `case " << expectedCase << "` but got `case " << caseValue << "`";
        }
        ++expectedCase;

        auto* branch = result.addRegion();
        if (parseRegionWithArgs(*branch)) {
            return failure();
        }
    }

    // Optional `default args(...) { ... }`.
    if (succeeded(parser.parseOptionalKeyword("default"))) {
        if (parseRegionWithArgs(*defaultRegion)) {
            return failure();
        }
    }

    result.addTypes(resultTypes);

    if (parser.parseOptionalAttrDict(result.attributes)) {
        return failure();
    }

    return success();
}

static bool isReachable(SwitchOp op, Region& region) {
    // Region zero is the default. Its first possible selector follows the last case.
    const auto number = region.getRegionNumber();
    const auto selector = number == 0 ? op.getBranches().size() : number - 1;
    return llvm::isUIntN(op.getSelection().getType().getIntOrFloatBitWidth(), selector);
}

void SwitchOp::getSuccessorRegions(RegionBranchPoint point,
                                   SmallVectorImpl<RegionSuccessor>& regions) {
    if (auto yield = point.getTerminatorPredecessorOrNull()) {
        if (isReachable(*this, *yield->getParentRegion())) {
            regions.emplace_back(getOperation());
        }
        return;
    }
    for (auto& region : (*this)->getRegions()) {
        if (!region.empty() && isReachable(*this, region)) {
            regions.emplace_back(&region);
        }
    }
}

LogicalResult SwitchOp::verifyRegions() {
    // MLIR checks signatures only along the edges reported above.
    for (auto& region : (*this)->getRegions()) {
        if (region.empty() || isReachable(*this, region)) {
            continue;
        }
        if (!llvm::equal(region.getArgumentTypes(), getInValues().getTypes())) {
            return emitOpError("unreachable region arguments must match the input types");
        }
        if (!llvm::equal(region.front().getTerminator()->getOperandTypes(), getResultTypes())) {
            return emitOpError("unreachable region must yield the result types");
        }
    }
    return success();
}

ValueRange SwitchOp::getSuccessorInputs(RegionSuccessor successor) {
    if (auto* region = successor.getSuccessor()) {
        return region->getArguments();
    }
    return getResults();
}

// Adapted from
// https://github.com/llvm/llvm-project/blob/a58268a77cdbfeb0b71f3e76d169ddd7edf7a4df/mlir/lib/Dialect/SCF/IR/SCF.cpp#L496
void ForOp::print(OpAsmPrinter& p) {
    auto inValues = getInValues();
    auto inductionVar = getBody().getArgument(0);
    auto regionArgs = getBody().getArguments().drop_front(1);

    p << " " << inductionVar << " = " << getStart() << " to " << getStop() << " step " << getStep();

    if (!inValues.empty()) {
        printInitializationList(p, regionArgs, inValues, " args");
        p << " -> (" << inValues.getTypes() << ')';
    }

    p << " : " << inductionVar.getType() << ' ';

    p.printRegion(getRegion(),
                  /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/!inValues.empty());
    p.printOptionalAttrDict((*this)->getAttrs());
}

// Adapted from
// https://github.com/llvm/llvm-project/blob/a58268a77cdbfeb0b71f3e76d169ddd7edf7a4df/mlir/lib/Dialect/SCF/IR/SCF.cpp#L516
ParseResult ForOp::parse(OpAsmParser& parser, OperationState& result) {
    auto& builder = parser.getBuilder();
    Type type;

    OpAsmParser::Argument inductionVar;
    OpAsmParser::UnresolvedOperand start;
    OpAsmParser::UnresolvedOperand stop;
    OpAsmParser::UnresolvedOperand step;

    // Parse the induction variable followed by '='.
    if (parser.parseOperand(inductionVar.ssaName) || parser.parseEqual() ||
        // Parse loop bounds.
        parser.parseOperand(start) || parser.parseKeyword("to") || parser.parseOperand(stop) ||
        parser.parseKeyword("step") || parser.parseOperand(step)) {
        return failure();
    }

    // Parse the optional initial iteration arguments.
    llvm::SmallVector<OpAsmParser::Argument> regionArgs;
    llvm::SmallVector<OpAsmParser::UnresolvedOperand> operands;
    regionArgs.push_back(inductionVar);

    // Parse assignment list and result types list.
    bool hasArgs = succeeded(parser.parseOptionalKeyword("args"));
    if (hasArgs) {
        if (parser.parseAssignmentList(regionArgs, operands) ||
            parser.parseArrowTypeList(result.types)) {
            return failure();
        }
    }

    if (regionArgs.size() != result.types.size() + 1) {
        return parser.emitError(parser.getNameLoc(),
                                "mismatch in number of loop-carried values and defined values");
    }

    // Parse type.
    if (parser.parseColon() || parser.parseType(type)) {
        return failure();
    }

    // Set block argument types so that they are known when parsing the region.
    regionArgs.front().type = type;
    for (auto [arg, argType] : llvm::zip_equal(llvm::drop_begin(regionArgs), result.types)) {
        arg.type = argType;
    }

    // Parse the body region.
    auto* body = result.addRegion();
    if (parser.parseRegion(*body, regionArgs)) {
        return failure();
    }
    ForOp::ensureTerminator(*body, builder, result.location);

    // Resolve input operands.
    if (parser.resolveOperand(start, type, result.operands) ||
        parser.resolveOperand(stop, type, result.operands) ||
        parser.resolveOperand(step, type, result.operands)) {
        return failure();
    }
    if (hasArgs) {
        for (auto argOperandType :
             llvm::zip_equal(llvm::drop_begin(regionArgs), operands, result.types)) {
            Type argOpType = std::get<2>(argOperandType);
            std::get<0>(argOperandType).type = argOpType;
            if (parser.resolveOperand(std::get<1>(argOperandType), argOpType, result.operands)) {
                return failure();
            }
        }
    }

    // Parse the optional attribute list.
    if (parser.parseOptionalAttrDict(result.attributes)) {
        return failure();
    }

    return success();
}

void ForOp::getSuccessorRegions(RegionBranchPoint /*point*/,
                                SmallVectorImpl<RegionSuccessor>& regions) {
    // Both entry and the backedge can continue or exit.
    regions.emplace_back(&getBody());
    regions.emplace_back(getOperation());
}

ValueRange ForOp::getSuccessorInputs(RegionSuccessor successor) {
    if (auto* region = successor.getSuccessor()) {
        auto args = region->getArguments();
        return args.empty() ? args : args.drop_front();
    }
    return getResults();
}

LogicalResult ForOp::verifyRegions() {
    if (getBody().args_empty()) {
        return emitOpError("expected an induction variable");
    }
    auto inductionVar = getBody().getArgument(0);
    auto inductionVarType = inductionVar.getType();
    if (inductionVarType != getStart().getType()) {
        return emitOpError("expected induction variable to be same type as start");
    }
    if (inductionVarType != getStop().getType()) {
        return emitOpError("expected induction variable to be same type as stop");
    }
    if (inductionVarType != getStep().getType()) {
        return emitOpError("expected induction variable to be same type as step");
    }

    return success();
}

// Adapted from
// https://github.com/llvm/llvm-project/blob/a58268a77cdbfeb0b71f3e76d169ddd7edf7a4df/mlir/lib/Dialect/SCF/IR/SCF.cpp#L3343
void WhileOp::print(OpAsmPrinter& p) {
    auto inValues = getInValues();
    auto outValues = getOutValues();

    // Emit `: (in_value_types) -> ( out_value_types )`
    p << " : (";
    if (!inValues.empty()) {
        p << inValues.getTypes();
    }
    p << ") -> (";
    if (!outValues.empty()) {
        p << outValues.getTypes();
    }
    p << ')';

    // before region: `args ( $assignments )`.
    // Define the mapping between operands and block arguments.
    auto& before = getBefore();
    auto beforeArgs = before.getArguments();
    printInitializationList(p, beforeArgs, inValues, " args");
    p << ' ';
    p.printRegion(before, /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/true);

    // after region: `args ( $names )`.
    // Block arguments only. The operands are already stated in the before region's `args(...)`.
    auto& after = getAfter();
    auto afterArgs = after.getArguments();
    p << " args(";
    llvm::interleaveComma(afterArgs, p);
    p << ") ";
    p.printRegion(after, /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/!inValues.empty());

    p.printOptionalAttrDict((*this)->getAttrs());
}

// Adapted from
// https://github.com/llvm/llvm-project/blob/a58268a77cdbfeb0b71f3e76d169ddd7edf7a4df/mlir/lib/Dialect/SCF/IR/SCF.cpp#L3303
ParseResult WhileOp::parse(OpAsmParser& parser, OperationState& result) {
    auto& builder = parser.getBuilder();

    auto* before = result.addRegion();
    auto* after = result.addRegion();

    // Parse `: (in_value_types) -> (out_value_types)`
    llvm::SmallVector<Type> inValueTypes;
    llvm::SmallVector<Type> outValueTypes;
    if (parser.parseColon()) {
        return failure();
    }
    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() {
            return parser.parseType(inValueTypes.emplace_back());
        })) {
        return failure();
    }
    if (parser.parseArrow()) {
        return failure();
    }
    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() {
            return parser.parseType(outValueTypes.emplace_back());
        })) {
        return failure();
    }

    // Parse before region
    llvm::SmallVector<OpAsmParser::Argument> beforeRegionArgs;
    llvm::SmallVector<OpAsmParser::UnresolvedOperand> beforeOperands;
    if (parser.parseKeyword("args")) {
        return failure();
    }
    if (parser.parseAssignmentList(beforeRegionArgs, beforeOperands)) {
        return failure();
    }
    if (beforeRegionArgs.size() != inValueTypes.size()) {
        return parser.emitError(parser.getNameLoc())
               << "expected " << inValueTypes.size() << " before arguments but got "
               << beforeRegionArgs.size();
    }
    for (auto [arg, ty] : llvm::zip_equal(beforeRegionArgs, inValueTypes)) {
        arg.type = ty;
    }
    if (parser.parseRegion(*before, beforeRegionArgs)) {
        return failure();
    }
    WhileOp::ensureTerminator(*before, builder, result.location);

    // Resolve operands
    if (parser.resolveOperands(beforeOperands, inValueTypes, parser.getCurrentLocation(),
                               result.operands)) {
        return failure();
    }

    // Parse after region
    llvm::SmallVector<OpAsmParser::Argument> afterRegionArgs;
    if (parser.parseKeyword("args")) {
        return failure();
    }
    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() {
            return parser.parseArgument(afterRegionArgs.emplace_back());
        })) {
        return failure();
    }
    if (afterRegionArgs.size() != outValueTypes.size()) {
        return parser.emitError(parser.getNameLoc())
               << "expected " << outValueTypes.size() << " after arguments but got "
               << afterRegionArgs.size();
    }
    for (auto [arg, ty] : llvm::zip_equal(afterRegionArgs, outValueTypes)) {
        arg.type = ty;
    }
    if (parser.parseRegion(*after, afterRegionArgs)) {
        return failure();
    }
    WhileOp::ensureTerminator(*after, builder, result.location);

    // Set result types
    result.addTypes(outValueTypes);

    if (parser.parseOptionalAttrDict(result.attributes)) {
        return failure();
    }

    return success();
}

void WhileOp::getSuccessorRegions(RegionBranchPoint point,
                                  SmallVectorImpl<RegionSuccessor>& regions) {
    if (point.isParent() ||
        point.getTerminatorPredecessorOrNull()->getParentRegion() == &getAfter()) {
        regions.emplace_back(&getBefore());
        return;
    }
    regions.emplace_back(&getAfter());
    regions.emplace_back(getOperation());
}

ValueRange WhileOp::getSuccessorInputs(RegionSuccessor successor) {
    if (auto* region = successor.getSuccessor()) {
        return region->getArguments();
    }
    return getResults();
}

LogicalResult WhileOp::verifyRegions() {
    auto operands = getBefore().front().getTerminator()->getOperands();
    if (operands.empty() || !operands.front().getType().isSignlessInteger(1)) {
        return emitOpError("before region must yield an i1 condition first");
    }
    return success();
}

MutableOperandRange YieldOp::getMutableSuccessorOperands(RegionSuccessor /*successor*/) {
    auto loop = dyn_cast<WhileOp>((*this)->getParentOp());
    // The condition selects the successor but is not forwarded to it.
    if (loop && (*this)->getParentRegion() == &loop.getBefore() && getNumOperands() != 0) {
        return getOutValuesMutable().slice(1, getNumOperands() - 1);
    }
    return getOutValuesMutable();
}

//===----------------------------------------------------------------------===//
// jeff op builders.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// jeff op canonicalizers.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// jeff op verifiers.
//===----------------------------------------------------------------------===//
