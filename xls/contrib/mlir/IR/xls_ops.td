#ifndef XLS_CONTRIB_MLIR_IR_OPS
#define XLS_CONTRIB_MLIR_IR_OPS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "xls/contrib/mlir/IR/interfaces.td"

def Xls_Dialect : Dialect {
  let name = "xls";
  let cppNamespace = "mlir::xls";

  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let hasConstantMaterializer = 1;
}

class Xls_Op<string mnemonic, list<Trait> traits = []> :
    Op<Xls_Dialect, mnemonic, traits>;

class Xls_Type<string name, list<Trait> traits = [],
               string baseCppClass = "::mlir::Type">
    : TypeDef<Xls_Dialect, name, traits, baseCppClass> {}

def Xls_TokenType : Xls_Type<"Token"> {
  let summary = "Token used for enforcing ordering between channel operations";
  let description = [{
    A type used to enforce ordering between channel operations. The token type
    has no value and all tokens are identical. A token is purely symbolic /
    semantic and has no correlate in hardware.
  }];
  let mnemonic = "token";
}

def Xls_ArrayType : Xls_Type<"Array", [ShapedTypeInterface]> {
  let summary = "array";
  let mnemonic = "array";
  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    TypeParameter<"::mlir::Type", "Underlying type">:$element_type
  );
  let assemblyFormat = "`<` custom<DimensionList>($shape) `` $element_type `>`";
  let builders = [
    TypeBuilderWithInferredContext<(ins "int":$num_elements,
                                        "::mlir::Type":$element_type), [{
      return Base::get(element_type.getContext(), ArrayRef<int64_t>{num_elements}, element_type);
    }]>
  ];
  let extraClassDeclaration = [{
    bool hasRank() const { return true; }
    ::mlir::ShapedType cloneWith(std::optional<llvm::ArrayRef<int64_t>> shape,
                                 Type elementType) {
      assert(0 && "ArrayType::cloneWith unimplemented!");
      return {};
    }
  }];
}

def Xls_OpaqueType : Xls_Type<"Opaque"> {
  let summary = "Opaque type used for interfacing with DSLX";
  let description = [{
    A type used to interface with DSLX. The opaque type allows DSLX function
    parameter and return types to be type-erased.

    The only way of producing an opaque type is by calling a DSLX function.

    Opaque types are parametric on an arbitrary string to aid typechecking.
  }];
  let mnemonic = "opaque";
  let parameters = (ins
    TypeParameter<"::mlir::StringAttr", "Tag">:$tag
  );
  let assemblyFormat = "`<` $tag `>`";
}

// An operation that can be applied to either tensors or arrays. Used for
// packing/unpacking operations like ArrayOp and TupleIndexOp that do not care
// about the nested type of their operands.
def TensorArrayTypeFungible : NativeOpTrait<"TensorArrayTypeFungible"> {
  let cppNamespace = "::mlir::xls";
}

// We represent bits as signless integers. We allow tensors of bits, these will
// be flattened during code generation.
defvar Xls_ScalarBits = AnyTypeOf<[AnySignlessInteger, Index, AnyFloat]>;
defvar Xls_Bits = AnyTypeOf<[StaticShapeTensorOf<[Xls_ScalarBits]>,
                             Xls_ArrayType,
                             Xls_ScalarBits,
                             Xls_OpaqueType]>;
defvar Xls_ScalarBit = I1;
defvar Xls_Bit = AnyTypeOf<[Xls_ScalarBit,
                            StaticShapeTensorOf<[Xls_ScalarBit]>]>;
defvar Xls_BitsOrTuple = AnyTypeOf<[Xls_Bits, NestedTupleOf<[Xls_Bits]>]>;
defvar Xls_BitsOrTupleOrToken = AnyTypeOf<[
  Xls_Bits, NestedTupleOf<[Xls_Bits]>, Xls_TokenType]>;

// Base class for XLS dialect attributes.
class Xls_Attr<string name, list<Trait> traits = []>
    : AttrDef<Xls_Dialect, name, traits> {
  let cppClassName = name;
  let mnemonic = ?;
}

// Perform one of two kinds of linkage:
// - import - import to XLS and allow co-optimization;
// - foreign - import to XLS but tag as foreign/do not allow co-optimization;
def Xls_LinkageKindImport : I32EnumAttrCase<"kImport", 0, "import">;
def Xls_LinkageKindForeign : I32EnumAttrCase<"kForeign", 1, "foreign">;
def Xls_LinkageKind : I32EnumAttr<"LinkageKind", "XLS linkage kind",
  [Xls_LinkageKindImport, Xls_LinkageKindForeign]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::xls";
}
def Xls_LinkageKindAttr : EnumAttr<Xls_Dialect, Xls_LinkageKind, "linkage_kind"> {
  let assemblyFormat = "$value";
}

def Xls_TranslationLinkage : Xls_Attr<"TranslationLinkage"> {
  let summary = "Translation linkage attribute";
  let description = [{
    Refers to a DSLX package and symbol to resolve at translation time.
    If specified, `delay_ps` overrides the global default delay for a foreign function.
  }];
  let parameters = (ins
    "::mlir::SymbolRefAttr":$package,
    "::mlir::StringAttr":$function,
    DefaultValuedParameter<"mlir::xls::LinkageKind", "LinkageKind::kImport">:$kind,
    OptionalParameter<"std::optional<int64_t>">:$delay_ps
  );
  let mnemonic = "translation_linkage";
  let assemblyFormat = [{
    `<` $package `:` $function (`,` $kind^)? (`,` `delay` `=` $delay_ps^)? `>`
  }];
  let attrName = "xls.translation_linkage";
}

def Xls_FlopKindNone        : I32EnumAttrCase<"kNone", 0, "none"> {
  let summary = "No flop.";
  let description = [{
    Adds no buffer to the input/output.

    See https://google.github.io/xls/codegen_options/#io-behavior for more information.
  }];
}
def Xls_FlopKindFlop        : I32EnumAttrCase<"kFlop", 1, "flop"> {
  let summary = "Basic flop.";
  let description = [{
    Adds a pipeline stage to the input/output. This is essentially a single-element FIFO

    See https://google.github.io/xls/codegen_options/#io-behavior for more information.
  }];
}
def Xls_FlopKindSkid        : I32EnumAttrCase<"kSkid", 2, "skid"> {
  let summary = "Skip flop.";
  let description = [{
    Adds a skid buffer to the input/output. The skid buffer can hold 2 entries.

    See https://google.github.io/xls/codegen_options/#io-behavior for more information.
  }];
}
def Xls_FlopKindZeroLatency : I32EnumAttrCase<"kZeroLatency", 3, "zero_latency"> {
  let summary = "Zero-latency flop.";
  let description = [{
    Adds a zero-latency buffer to the input/output. This is essentially a
    single-element FIFO with bypass.

    See https://google.github.io/xls/codegen_options/#io-behavior for more information.
  }];
}
def Xls_FlopKind : I32EnumAttr<"FlopKind", "XLS flop kind",
  [Xls_FlopKindNone, Xls_FlopKindFlop, Xls_FlopKindSkid, Xls_FlopKindZeroLatency]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::xls";
}
def Xls_FlopKindAttr : EnumAttr<Xls_Dialect, Xls_FlopKind, "flop_kind"> {
  let summary = "Channel flop/buffer kind.";
  let description = [{
    The inputs/outputs of procs/blocks can optionally be fitted with one of a
    number of buffer types. This is specified on the channel connected to this
    proc input/output, using the `input_flop_kind` and `output_flop_kind`
    property.

    See https://google.github.io/xls/codegen_options/#io-behavior for more information.
  }];
  let assemblyFormat = "$value";
}

def Xls_FifoConfig : Xls_Attr<"FifoConfig"> {
  let summary = "FIFO Configuration Attribute";
  let description = [{
    Definies the properties of the physical FIFO to be instantiated from
    an (internal) channel.
  }];

  let parameters = (ins
    "int64_t":$fifo_depth,
    "bool":$bypass,
    "bool":$register_push_outputs,
    "bool":$register_pop_outputs
  );

  let mnemonic = "fifo_config";

  let assemblyFormat = "`<` struct(params) `>`";
}

def Xls_BoundaryChannelAttr : Xls_Attr<"BoundaryChannelAttr"> {
  let summary = "Boundary channel attribute";
  let description = [{
    Contains attributes associated with boundary channels for SprocOps.
  }];
  let parameters = (ins
    "::mlir::StringAttr":$name,
    OptionalParameter<"FifoConfig", "">:$fifo_config,
    OptionalParameter<"FlopKindAttr", "">:$input_flop_kind,
    OptionalParameter<"FlopKindAttr", "">:$output_flop_kind
  );
  let mnemonic = "boundary_channel";
  let assemblyFormat = "`<` struct(params) `>`";
}

def Xls_BoundaryChannelArrayAttr :
  TypedArrayAttrBase<Xls_BoundaryChannelAttr, "array of boundary_channel">;

def Xls_ChannelDirectionRecv : I32EnumAttrCase<"kSend", 0, "send">;
def Xls_ChannelDirectionSend : I32EnumAttrCase<"kRecv", 1, "recv">;
def Xls_ChannelDirection : I32EnumAttr<"ChannelDirection", "XLS channel direction",
  [Xls_ChannelDirectionRecv, Xls_ChannelDirectionSend]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::xls";
}

def Xls_IoConstraintAttr : Xls_Attr<"IoConstraintAttr"> {
  let summary = "IO constraint attribute";
  let description = [{
      Mlir Attribute for xls::IOConstraint.

      See:
      https://github.com/google/xls/blob/4c73f9c3094d1dd958e9db4cbcb99d27245124d4/xls/scheduling/scheduling_options.h#L64

      This represents a constraint saying that interactions on the given
      `source_channel` of the type specified by the given `source_direction`
      must occur between `minimum_latency` and `maximum_latency` (inclusive)
      cycles before interactions on the given `target_channel` of the type
      specified by the given `target_direction`.
  }];
  let parameters = (ins
    AttrOrTypeParameter<"::mlir::FlatSymbolRefAttr", "source channel">:$source_channel,
    AttrOrTypeParameter<"ChannelDirection", "source direction">:$source_direction,
    AttrOrTypeParameter<"::mlir::FlatSymbolRefAttr", "target channel">:$target_channel,
    AttrOrTypeParameter<"ChannelDirection", "target direction">:$target_direction,
    "int64_t":$min_latency,
    "int64_t":$max_latency
  );
  let mnemonic = "io_constraint";
  let assemblyFormat = "`<` struct(params) `>`";
}

def Xls_IoConstraintsAttr : ArrayOfAttr<Xls_Dialect, "IoConstraints",
                                        "io_constraints", "IoConstraintAttr"> {
  let summary = "Array of IO constraints";
  let description = [{
    Array of IO constraints.
  }];
  let assemblyFormat = "`{` (`}`) : ($value^ `` `}`)?";
}

class GetShapeSplat<string name> :
    StrFunc<"getShapeSplat($" # name # ".getType())">;

// Validates that the shape of all of `names` are the same. Handles scalar and
// shaped types. Handles variadics.
class ShapesAreConsistent<list<string> names> :
    AllMatchSameOperatorTrait<names, GetShapeSplat<"_self">.result, "shape">;

class Xls_UnaryOp<string name, list<Trait> traits = []> :
  Xls_Op<name, !listconcat(traits, [
    ShapesAreConsistent<["operand", "result"]>,
    Elementwise,
    Scalarizable,
  ])> {
  let assemblyFormat = [{
    $operand prop-dict attr-dict
    `:` custom<SameOperandsAndResultType>(type($operand), type($result))
  }];
}

class Xls_BinaryOp<string name, list<Trait> traits = []> :
  Xls_Op<name, !listconcat(traits, [
    ShapesAreConsistent<["lhs", "rhs", "result"]>,
    Elementwise,
    Scalarizable,
  ])> {
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict
    `:` custom<SameOperandsAndResultType>(type($lhs), type($rhs), type($result))
  }];
}

class Xls_NaryOp<string name, list<Trait> traits = []> :
  Xls_Op<name, !listconcat(traits, [
    ShapesAreConsistent<["inputs", "result"]>,
    Elementwise,
    Scalarizable
  ])> {
  let assemblyFormat = [{
    $inputs attr-dict
    `:` custom<VariadicSameOperandsAndResultType>(
        ref($inputs), type($inputs), type($result))
  }];
  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$inputs), [{
      build($_builder, $_state, inputs.front().getType(), inputs);
    }]>,
    // Common case of a binary op.
    OpBuilder<(ins "::mlir::Value":$lhs, "::mlir::Value":$rhs), [{
      build($_builder, $_state, lhs.getType(), {lhs, rhs});
    }]>
  ];
}

class Xls_NonScalarizableNaryOp<string name, list<Trait> traits = []> :
  Xls_Op<name, !listconcat(traits, [
    ShapesAreConsistent<["inputs", "result"]>,
  ])> {
  let assemblyFormat = [{
    $inputs attr-dict
    `:` custom<VariadicSameOperandsAndResultType>(
        ref($inputs), type($inputs), type($result))
  }];
}

//===----------------------------------------------------------------------===//
// Unary bitwise operations
//===----------------------------------------------------------------------===//

def Xls_IdentityOp : Xls_UnaryOp<"identity", [Pure, SameOperandsAndResultType]> {
  let summary = "Identity operation";
  let description = [{
    result = operand
  }];
  let arguments = (ins
    AnyType:$operand
  );
  let results = (outs
    AnyType:$result
  );
}

def Xls_NotOp : Xls_UnaryOp<"not", [Pure, SameOperandsAndResultType]> {
  let summary = "Complement operation";
  let description = [{
    result = ~operand
  }];
  let arguments = (ins
    Xls_Bits:$operand
  );
  let results = (outs
    Xls_Bits:$result
  );
}

//===----------------------------------------------------------------------===//
// Variadic bitwise operations
//===----------------------------------------------------------------------===//

def Xls_AndOp : Xls_NaryOp<"and", [Commutative, Pure, SameOperandsAndResultType]> {
  let summary = "Bitwise AND operation";
  let description = [{
    result = operand_0 & ... & operand_{N-1}
  }];
  let arguments = (ins
    Variadic<Xls_Bits>:$inputs
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_NandOp : Xls_NaryOp<"nand", [Commutative, Pure, SameOperandsAndResultType]> {
  let summary = "Bitwise NAND operation";
  let description = [{
    result = ~(operand_0 & ... & operand_{N-1})
  }];
  let arguments = (ins
    Variadic<Xls_Bits>:$inputs
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_OrOp : Xls_NaryOp<"or", [Commutative, Pure, SameOperandsAndResultType]> {
  let summary = "Bitwise OR operation";
  let description = [{
    result = operand_0 | ... | operand_{N-1}
  }];
  let arguments = (ins
    Variadic<Xls_Bits>:$inputs
  );
  let results = (outs
    Xls_Bits:$result
  );
}


def Xls_NorOp : Xls_NaryOp<"nor", [Commutative, Pure, SameOperandsAndResultType]> {
  let summary = "Bitwise NOR operation";
  let description = [{
    result = ~(operand_0 | ... | operand_{N-1})
  }];
  let arguments = (ins
    Variadic<Xls_Bits>:$inputs
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_XorOp : Xls_NaryOp<"xor", [Commutative, Pure, SameOperandsAndResultType]> {
  let summary = "Bitwise XOR operation";
  let description = [{
    result = operand_0 ^ ... ^ operand_{N-1}
  }];
  let arguments = (ins
    Variadic<Xls_Bits>:$inputs
  );
  let results = (outs
    Xls_Bits:$result
  );
}

//===----------------------------------------------------------------------===//
// Bitwise reduction operations
//===----------------------------------------------------------------------===//

class Xls_ReductionOp<string name, list<Trait> traits = []> :
  Xls_Op<name, !listconcat(traits, [
    ShapesAreConsistent<["input", "result"]>,
    Elementwise,
    Scalarizable,
  ])> {
  let arguments = (ins
    Xls_Bits:$input
  );
  let results = (outs
    Xls_Bit:$result
  );
  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, $result)
  }];
}

def Xls_AndReductionOp : Xls_ReductionOp<"and_reduce", [Commutative, Pure]> {
  let summary = "Unary AND reduction operation";
  let description = [{
    result = operand[0] & operand[1] & ...
  }];
}

def Xls_OrReductionOp : Xls_ReductionOp<"or_reduce", [Commutative, Pure]> {
  let summary = "Unary OR reduction operation";
  let description = [{
    result = operand[0] | operand[1] | ...
  }];
}

def Xls_XorReductionOp : Xls_ReductionOp<"xor_reduce", [Commutative, Pure]> {
  let summary = "Unary XOR reduction operation";
  let description = [{
    result = operand[0] ^ operand[1] ^ ...
  }];
}

//===----------------------------------------------------------------------===//
// Arithmetic unary operations
//===----------------------------------------------------------------------===//

def Xls_NegOp : Xls_UnaryOp<"neg", [Pure, SameOperandsAndResultType]> {
  let summary = "Integer negation operation";
  let description = [{
    result = -operand
  }];
  let arguments = (ins
    Xls_Bits:$operand
  );
  let results = (outs
    Xls_Bits:$result
  );
}

//===----------------------------------------------------------------------===//
// Arithmetic binary operations
//===----------------------------------------------------------------------===//

class Xls_ArithBinaryOp<string name, string desc, list<Trait> traits = []>
    : Xls_BinaryOp<name, !listconcat(traits, [
        Pure,
      ]) > {
  let summary = !strconcat(desc, " operation");
  let description = summary;
  let arguments = (ins
    Xls_Bits:$lhs,
    Xls_Bits:$rhs
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$lhs, "int":$rhs), [{
      ::mlir::Value rhs_val = ConstantScalarOp::create($_builder, lhs.getLoc(), lhs.getType(), $_builder.getI32IntegerAttr(rhs));
      build($_builder, $_state, lhs.getType(), lhs, rhs_val);
    }]>
  ];
  let results = (outs
    Xls_Bits:$result
  );
}

class Xls_PartialProdOp<string name, string desc> :  Xls_Op<name, [
  Pure,
  ShapesAreConsistent<["lhs", "rhs", "result_lhs", "result_rhs"]>,
  Elementwise,
  Scalarizable,
  AllTypesMatch<["result_lhs", "result_rhs"]>
]> {
  let summary = !strconcat(desc, " operation");
  let description = summary;
  let arguments = (ins
    Xls_Bits:$lhs,
    Xls_Bits:$rhs
  );
  let results = (outs
    Xls_Bits:$result_lhs,
    Xls_Bits:$result_rhs
  );
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` functional-type(operands, results)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Type":$result_type, "::mlir::Value":$lhs, "::mlir::Value":$rhs), [{
      build($_builder, $_state, result_type, result_type, lhs, rhs);
    }]>,
  ];
}

def Xls_AddOp : Xls_ArithBinaryOp<"add", "addition", [SameOperandsAndResultType]> {
  let hasFolder = 1;
}
def Xls_SmulOp : Xls_ArithBinaryOp<"smul", "signed multiplication">;
def Xls_SmulpOp : Xls_PartialProdOp<"smulp", [{
  Signed partial product multiply.

  Returns two results such that:
    result_lhs + result_rhs = lhs * rhs

  The exact behavior of this operation is not fully defined: Any two values
  such that the above holds are a valid result.

  The two results must have the same (scalar) bitwidth, but there are no other
  constraints: The two operands can be of arbitrary (scalar) bitwidths.
}]>;
def Xls_UmulOp : Xls_ArithBinaryOp<"umul", "unsigned multiplication"> {
  let hasFolder = 1;
  let hasCanonicalizeMethod = 1;
}
def Xls_UmulpOp : Xls_PartialProdOp<"umulp", [{
  Unsigned partial product multiply.

  Returns two results such that:
    result_lhs + result_rhs = lhs * rhs

  The exact behavior of this operation is not fully defined: Any two values
  such that the above holds are a valid result.

  The two results must have the same (scalar) bitwidth, but there are no other
  constraints: The two operands can be of arbitrary (scalar) bitwidths.
}]>;
def Xls_SdivOp : Xls_ArithBinaryOp<"sdiv", "signed division", [SameOperandsAndResultType]>;
def Xls_SmodOp : Xls_ArithBinaryOp<"smod", "signed modulo", [SameOperandsAndResultType]>;
def Xls_SubOp : Xls_ArithBinaryOp<"sub", "subtraction", [SameOperandsAndResultType]>;
def Xls_UdivOp : Xls_ArithBinaryOp<"udiv", "unsigned division", [SameOperandsAndResultType]>;
def Xls_UmodOp : Xls_ArithBinaryOp<"umod", "unsigned modulo", [SameOperandsAndResultType]>;

//===----------------------------------------------------------------------===//
// Comparison operations
//===----------------------------------------------------------------------===//

class Xls_ComparisonOp<string name, Type operand_type>
    : Xls_BinaryOp<name, [Pure, SameTypeOperands]> {
  let summary = !strconcat(name, " comparison");
  let description = summary;
  let arguments = (ins
    operand_type:$lhs,
    operand_type:$rhs
  );
  let results = (outs
    Xls_Bit:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$lhs, "::mlir::Value":$rhs), [{
      build($_builder, $_state, getI1TypeOf(lhs.getType()), lhs, rhs);
    }]>,
    OpBuilder<(ins "::mlir::Value":$lhs, "int":$rhs), [{
      ::mlir::Value rhs_val = ConstantScalarOp::create($_builder, lhs.getLoc(), lhs.getType(), $_builder.getI32IntegerAttr(rhs));
      build($_builder, $_state, getI1TypeOf(lhs.getType()), lhs, rhs_val);
    }]>,
  ];
}

def Xls_EqOp : Xls_ComparisonOp<"eq", Xls_BitsOrTuple>;
def Xls_NeOp : Xls_ComparisonOp<"ne", Xls_BitsOrTuple>;
def Xls_SgeOp : Xls_ComparisonOp<"sge", Xls_Bits>;
def Xls_SgtOp : Xls_ComparisonOp<"sgt", Xls_Bits>;
def Xls_SleOp : Xls_ComparisonOp<"sle", Xls_Bits>;
def Xls_SltOp : Xls_ComparisonOp<"slt", Xls_Bits>;
def Xls_UgeOp : Xls_ComparisonOp<"uge", Xls_Bits>;
def Xls_UgtOp : Xls_ComparisonOp<"ugt", Xls_Bits>;
def Xls_UleOp : Xls_ComparisonOp<"ule", Xls_Bits>;
def Xls_UltOp : Xls_ComparisonOp<"ult", Xls_Bits>;

//===----------------------------------------------------------------------===//
// Shift operations
//===----------------------------------------------------------------------===//

class Xls_ShiftOp<string name, string desc>
    : Xls_BinaryOp<name, [Pure, AllTypesMatch<["lhs", "result"]>]> {
  let summary = !strconcat(desc, " operation");
  let description = summary;
  let arguments = (ins
    Xls_Bits:$lhs,
    Xls_Bits:$rhs
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_ShllOp : Xls_ShiftOp<"shll", "Shift left logical">;
def Xls_ShraOp : Xls_ShiftOp<"shra", "Shift right arithmetic">;
def Xls_ShrlOp : Xls_ShiftOp<"shrl", "Shift right logical">;

//===----------------------------------------------------------------------===//
// Extension operations
//===----------------------------------------------------------------------===//

def Xls_ZeroExtOp : Xls_UnaryOp<"zero_ext", [Pure, SameOperandsAndResultShape]> {
  let summary = "Zero extend";
  let description = [{
    Zero-extends a value: turns its bit-length into the new target bit-length by
    filling zeroes in the most significant bits.
  }];
  let arguments = (ins
    Xls_Bits:$operand
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_SignExtOp : Xls_UnaryOp<"sign_ext", [Pure, SameOperandsAndResultShape]> {
  let summary = "Sign extend";
  let description = [{
    Sign-extends a value: turns its bit-length into the new target bit-length by
    filling in the most significant bits (MSbs) with the following policy:

      * ones in the MSbs if the MSb of the original value was set, or
      * zeros in the MSbs if the MSb of the original value was unset.
  }];
  let arguments = (ins
    Xls_Bits:$operand
  );
  let results = (outs
    Xls_Bits:$result
  );
}

//===----------------------------------------------------------------------===//
// Channel operations
//===----------------------------------------------------------------------===//

def Xls_BlockingReceiveOp : Xls_Op<"blocking_receive", [
  TensorArrayTypeFungible,
  PredicatableOpInterface,
  CallOpInterface,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Receives a data value from a specified channel.";
  let description = [{
    Receives a data value from a specified channel. The type of the data value
    is determined by the channel. An optional predicate value conditionally
    enables the receive operation. A blocking receive waits (or blocks) until
    valid data is present at the channel.

    If the predicate is false the data values in the result are zero-filled.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    Optional<I1>:$predicate,
    SymbolRefAttr:$channel
  );
  let results = (outs
    Xls_TokenType:$tkn_out,
    Xls_BitsOrTuple:$result
  );
  let assemblyFormat = [{
    $tkn `,` ($predicate^ `,`)? $channel attr-dict `:` type($result)
  }];
  let extraClassDeclaration = [{
    ::mlir::Value getCondition() {
      return getPredicate();
    }
    void setCondition(::mlir::Value condition) {
      getPredicateMutable().assign(condition);
    }
    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return getChannel();
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callable) {
      llvm_unreachable("setCalleeFromCallable is not supported");
    }
    ::mlir::Operation::operand_range getArgOperands() {
      return {getOperands().end(), getOperands().end()};
    }
    ::mlir::MutableOperandRange getArgOperandsMutable() { return {getOperation()}; }

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

def Xls_NonblockingReceiveOp : Xls_Op<"nonblocking_receive", [
  TensorArrayTypeFungible,
  PredicatableOpInterface,
  CallOpInterface,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Receives a data value from a specified channel.";
  let description = [{
    Receives a data value from a specified channel. The type of the data value
    is determined by the channel. An optional predicate value conditionally
    enables the receive operation. Compared to a blocking receive, a
    non-blocking receive has an additional entry in its return tuple of type
    bits[1] denoting whether the data read is valid.

    If the predicate is false the data values in the result are zero-filled.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    Optional<I1>:$predicate,
    SymbolRefAttr:$channel
  );
  let results = (outs
    Xls_TokenType:$tkn_out,
    Xls_BitsOrTuple:$result,
    I1:$valid
  );
  let assemblyFormat = [{
    $tkn `,` ($predicate^ `,`)? $channel attr-dict `:` type($result)
  }];
  let extraClassDeclaration = [{
    ::mlir::Value getCondition() {
      return getPredicate();
    }
    void setCondition(::mlir::Value condition) {
      getPredicateMutable().assign(condition);
    }
    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return getChannel();
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callable) {
      llvm_unreachable("setCalleeFromCallable is not supported");
    }
    ::mlir::Operation::operand_range getArgOperands() {
      return {getOperands().end(), getOperands().end()};
    }
    ::mlir::MutableOperandRange getArgOperandsMutable() {
      return {getOperation()};
    }
    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

def Xls_SendOp : Xls_Op<"send", [
  TensorArrayTypeFungible,
  PredicatableOpInterface,
  CallOpInterface,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Sends data to a specified channel.";
  let description = [{
    Sends data to a specified channel. The type of the data values is determined
    by the channel. An optional predicate value conditionally enables the send
    operation.

    The type of data must match the type supported by the channel.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    Xls_BitsOrTuple:$data,
    Optional<I1>:$predicate,
    SymbolRefAttr:$channel
  );
  let results = (outs
    Xls_TokenType:$result
  );
  let assemblyFormat = [{
    $tkn `,` $data `,` ($predicate^ `,`)? $channel attr-dict `:` type($data)
  }];
  let extraClassDeclaration = [{
    ::mlir::Value getCondition() {
      return getPredicate();
    }
    void setCondition(::mlir::Value condition) {
      getPredicateMutable().assign(condition);
    }
    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return getChannel();
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callable) {
      llvm_unreachable("setCalleeFromCallable is not supported");
    }
    ::mlir::Operation::operand_range getArgOperands() {
      return {getOperands().end(), getOperands().end()};
    }
    ::mlir::MutableOperandRange getArgOperandsMutable() { return {getOperation()}; }

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

//===----------------------------------------------------------------------===//
// Array operations
//===----------------------------------------------------------------------===//

def Xls_ArrayOp : Xls_NonScalarizableNaryOp<"array", [
  Pure,
  SameTypeOperands,
  TensorArrayTypeFungible,
  DeclareOpInterfaceMethods<LiteralMemberOpInterface>
]> {
  let summary = "Array creation operation";
  let description = [{
    Constructs an array of its operands.
  }];
  let arguments = (ins
    Variadic<AnyType>:$inputs
  );
  let results = (outs
    Xls_ArrayType:$result
  );
  let hasVerifier = 1;
}

def Xls_ArrayZeroOp : Xls_Op<"array_zero", [Pure, TensorArrayTypeFungible]> {
  let summary = "Array creation operation from a zero constant";
  let description = [{
    Constructs an array by splatting the zero constant.
  }];
  let results = (outs
    Xls_ArrayType:$result
  );
}

def Xls_ArrayIndexOp : Xls_Op<"array_index", [Pure, ShapesAreConsistent<["array", "result"]>,
                                              TensorArrayTypeFungible]> {
  let summary = "Array indexing operation";
  let description = [{
    Returns a single element from an array-typed operand.
  }];
  let arguments = (ins
    Xls_ArrayType:$array,
    // Note we only support a single index as Array is not multidimensional.
    Xls_Bits:$index
  );
  let results = (outs
    AnyType:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$array, "::mlir::Value":$index), [{
      ::Type element_type =
        ::cast<ArrayType>(array.getType()).getElementType();
      build($_builder, $_state, element_type, array, index);
    }]>
  ];
  let hasCanonicalizeMethod = 1;
}

def Xls_ArrayIndexStaticOp : Xls_Op<"array_index_static", [Pure, ShapesAreConsistent<["array", "result"]>,
                                                           TensorArrayTypeFungible]> {
  let summary = "Array indexing operation";
  let description = [{
    Returns a single element from an array-typed operand.
  }];
  let arguments = (ins
    Xls_ArrayType:$array,
    // Note we only support a single index as Array is not multidimensional.
    I64Attr:$index
  );
  let results = (outs
    AnyType:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$array, "int":$index), [{
      ::Type element_type =
        ::cast<ArrayType>(array.getType()).getElementType();
      build($_builder, $_state, element_type, array, index);
    }]>
  ];
  let hasCanonicalizeMethod = 1;
}

def Xls_ArraySliceOp : Xls_Op<"array_slice", [Pure, ShapesAreConsistent<["array", "start", "result"]>,
                                              TensorArrayTypeFungible]> {
  let summary = "Array slicing operation";
  let description = [{
    Returns a slice of an array.
  }];
  let arguments = (ins
    Xls_ArrayType:$array,
    Xls_Bits:$start,
    I64Attr:$width
  );
  let results = (outs
    Xls_ArrayType:$result
  );
}

def Xls_ArrayUpdateOp : Xls_Op<"array_update", [Pure, ShapesAreConsistent<["array", "value", "result"]>,
                                                TensorArrayTypeFungible]> {
  let summary = "Array updating operation";
  let description = [{
    Returns a modified copy of an array.
  }];
  let arguments = (ins
    Xls_ArrayType:$array,
    Xls_BitsOrTuple:$value,
    Xls_Bits:$index
  );
  let results = (outs
    Xls_ArrayType:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$array, "::mlir::Value":$value, "::mlir::Value":$index), [{
      build($_builder, $_state, array.getType(), array, value, index);
    }]>
  ];

}

def Xls_ArrayUpdateSliceOp : Xls_Op<"array_update_slice", [Pure, ShapesAreConsistent<["array", "slice", "result"]>,
                                                            TensorArrayTypeFungible]> {
  let summary = "Array updating operation";
  let description = [{
    Returns an array with a slice updated. The slice is specified by a variable
    start index and a fixed width.
  }];
  let arguments = (ins
    Xls_ArrayType:$array,
    Xls_ArrayType:$slice,
    // TODO(jpienaar): Expand to support Xls_ScalarBits.
    I32:$start,
    I64Attr:$width
  );
  let results = (outs
    Xls_ArrayType:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$array, "::mlir::Value":$slice, "::mlir::Value":$index), [{
      int count = ::cast<ArrayType>(slice.getType()).getNumElements();
      build($_builder, $_state, array.getType(), array, slice, index, $_builder.getI64IntegerAttr(count));
    }]>
  ];
  // The custom<SameOperandsAndResultType> binds the array and result types.
  // The custom<ArrayUpdateSliceBrackets> binds the slice type.
  let assemblyFormat = [{
    $slice `into` $array `[` $start `+` `` `:` $width `]` attr-dict
    `:` custom<SameOperandsAndResultType>(type($array), type($result))
    custom<ArrayUpdateSliceBrackets>(
        ref(type($array)), ref($width), type($slice))
  }];
}

def Xls_ArrayConcatOp : Xls_Op<"array_concat", [Pure, TensorArrayTypeFungible]> {
  let summary = "Array concatenate";
  let description = [{
    Returns an array containing elements from all input arrays, concatenated.
  }];
  let arguments = (ins
    Variadic<Xls_ArrayType>:$arrays
  );
  let results = (outs
    Xls_ArrayType:$result
  );
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
}

//===----------------------------------------------------------------------===//
// Tuple operations
//===----------------------------------------------------------------------===//

def Xls_TupleOp : Xls_Op<"tuple", [
  Pure,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  DeclareOpInterfaceMethods<LiteralMemberOpInterface>,
  TensorArrayTypeFungible,
]> {
  let summary = "Tuple operation";
  let description = [{
    Constructs a tuple of its operands.
  }];
  let arguments = (ins
    Variadic<AnyType>:$operands
  );
  let results = (outs
    TupleOf<[AnyType]>:$result
  );
}

def Xls_TupleIndexOp : Xls_Op<"tuple_index", [Pure, TensorArrayTypeFungible]> {
  let summary = "Tuple indexing operation";
  let description = [{
    Returns a single element from a tuple-typed operand.
  }];
  let arguments = (ins
    TupleOf<[AnyType]>:$operand,
    I64Attr:$index
  );
  let results = (outs
    AnyType:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$operand, "int":$index), [{
      build($_builder, $_state,
            ::cast<::mlir::TupleType>(operand.getType()).getType(index),
            operand, $_builder.getI64IntegerAttr(index));
    }]>
  ];
  let hasCanonicalizeMethod = 1;
}

//===----------------------------------------------------------------------===//
// Bit-vector operations
//===----------------------------------------------------------------------===//

def Xls_BitSliceOp : Xls_UnaryOp<"bit_slice",
    [Pure, ShapesAreConsistent<["operand", "result"]>]> {
  let summary = "Bit slice";
  let description = [{
    Slices a contiguous range of bits from a bits-typed operand.
  }];
  let arguments = (ins
    Xls_Bits:$operand,
    I64Attr:$start,
    I64Attr:$width
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_BitSliceUpdateOp : Xls_Op<"bit_slice_update",
    [Pure, ShapesAreConsistent<["operand", "start", "update_value", "result"]>]> {
  let summary = "Bit slice update";
  let description = [{
    Replaces a contiguous range of bits in a bits-typed operand at a variable
    start index with a given value.
  }];
  let arguments = (ins
    Xls_Bits:$operand,
    Xls_Bits:$start,
    Xls_Bits:$update_value
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_DynamicBitSliceOp : Xls_Op<"dynamic_bit_slice",
    [Pure, ShapesAreConsistent<["operand", "result"]>]> {
  let summary = "Dynamic bit slice";
  let description = [{
    Slices a contiguous range of bits from a bits-typed operand, with variable
    starting index but fixed width. Out-of-bounds slicing is supported by
    treating all out-of-bounds bits as having value 0.
  }];
  let arguments = (ins
    Xls_Bits:$operand,
    Xls_Bits:$start,
    I64Attr:$width
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_ConcatOp : Xls_Op<"concat", [Pure]> {
  let summary = "Concatenate";
  let description = [{
    Concatenates and arbitrary number of bits-typed operands.
  }];
  let arguments = (ins
    Variadic<Xls_Bits>:$inputs
  );
  let results = (outs
    Xls_Bits:$result
  );
 let assemblyFormat = [{
    $inputs attr-dict `:` functional-type($inputs, $result)
  }];
}

def Xls_ReverseOp : Xls_UnaryOp<"reverse", [Pure, SameOperandsAndResultType]> {
  let summary = "Bit reversal";
  let description = [{
    Reverses the order of bits of its operand.
  }];
  let arguments = (ins
    Xls_Bits:$operand
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_DecodeOp : Xls_UnaryOp<"decode", [Pure, ShapesAreConsistent<["operand", "result"]>]> {
  let summary = "Binary decode";
  let description = [{
    Implements a binary decoder.

    decode converts the binary-encoded operand value into a one-hot result. For
    an operand value of n interpreted as an unsigned number the n-th result bit
    and only the n-th result bit is set. The width of the decode operation may
    be less than the maximum value expressible by the input (2**N - 1). If the
    encoded operand value is larger than the number of bits of the result the
    result is zero.

    The result width M must be less than or equal to 2**N where N is the operand width.
  }];
  let arguments = (ins
    Xls_Bits:$operand,
    I64Attr:$width
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_EncodeOp : Xls_UnaryOp<"encode", [Pure, ShapesAreConsistent<["operand", "result"]>]> {
  let summary = "Binary encode";
  let description = [{
    Implements a binary encoder.

    The result width M must be equal to log2(N).

    encode converts the one-hot operand value into a binary-encoded value of the
    "hot" bit of the input. If the n-th bit and only the n-th bit of the operand
    is set the result is equal the value n as an unsigned number.

    If multiple bits of the input are set the result is equal to the logical or
    of the results produced by the input bits individually. For example, if bit
    3 and bit 5 of an encode input are set the result is equal to 3 | 5 = 7.

    If no bits of the input are set the result is zero.
  }];
  let arguments = (ins
    Xls_Bits:$operand
  );
  let results = (outs
    Xls_Bits:$result
  );
}

def Xls_OneHotOp : Xls_UnaryOp<"one_hot", [Pure, ShapesAreConsistent<["operand", "result"]>]> {
  let summary = "One-hot encoding";
  let description = [{
    Produces a bits value with exactly one bit set. The index of the set bit
    depends upon the input value.

    This operation can be thought of like a command: "canonicalize/normalize
    this input value to be one-hot", where lsb_prio indicates which side of the
    bitvector wins in the case that there are multiple input bits set. Contrast
    this with the decode operation which instead converts a binary-encoded
    operand value into a one-hot value.

    (Note: once this operation has been applied to a value, the optimizer knows
    that the output has the one-hot property [i.e. exactly one bit is set],
    which helps the optimizer know that one-hot-select operations that use the
    output value as a selector are selecting between distinct values.)
  }];
  let arguments = (ins
    Xls_Bits:$operand,
    BoolAttr:$lsb_prio
  );
  let results = (outs
    Xls_Bits:$result
  );
}

//===----------------------------------------------------------------------===//
// Control-oriented operations
//===----------------------------------------------------------------------===//

def Xls_SelOp : Xls_Op<"sel", [
    Pure,
    ShapesAreConsistent<["cases", "otherwise", "result"]>,
    AttrSizedOperandSegments,
    Elementwise,
    Scalarizable]> {
  let summary = "Select";
  let description = [{
    Selects between operands based on a selector value.

    NOTE: The default case comes before the other cases!

    This behaves as if the selector indexes into the values given in cases,
    providing default if it is indexing beyond the given cases.
  }];
  let arguments = (ins
    Xls_Bits:$selector,
    Optional<Xls_BitsOrTuple>:$otherwise,  // Avoiding "default" as this is a C++ keyword.
    Variadic<Xls_BitsOrTuple>:$cases
  );
  let results = (outs
    Xls_BitsOrTuple:$result
  );
  let assemblyFormat = [{
    $selector `in` ` ` `[` $cases `]` (`else` $otherwise^)? attr-dict
    `:` `(` type($selector) `,` `[` type($cases) `]`
        (`,` type($otherwise)^)? `)` `->` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$selector, "::mlir::Value":$otherwise, "::mlir::ValueRange":$cases), [{
      build($_builder, $_state, otherwise.getType(), selector, otherwise, cases);
    }]>,
    OpBuilder<(ins "::mlir::Type":$resultType, "::mlir::Value":$selector, "::mlir::ValueRange":$cases), [{
      build($_builder, $_state, resultType, selector, mlir::Value(), cases);
    }]>,
    OpBuilder<(ins "::mlir::Value":$selector, "::mlir::ValueRange":$cases), [{
      assert(!cases.empty() && "'cases' must be non-empty");
      build($_builder, $_state, cases.front().getType(), selector, mlir::Value(), cases);
    }]>,
    // This builder provides a "Select" like interface. The operand ordering to
    // actually implement this is backwards, so we accept a tag-struct that
    // unambiguously names the parameters to the user.
    OpBuilder<(ins "SelectBuilder":$tag), [{
      build($_builder, $_state, tag.getType(), tag.getSelector(), tag.getThen(), ::ValueRange{tag.getElse()});
    }]>
  ];
}

def Xls_OneHotSelOp : Xls_Op<"one_hot_sel", [
  Pure,
  ShapesAreConsistent<["cases", "result"]>,
  Elementwise,
  Scalarizable]> {
  let summary = "One-hot select";
  let description = [{
    Selects between operands based on a one-hot selector, OR-ing all selected
    cases if more than one case is selected.

    See one_hot for an example of the one-hot selector invariant. Note that when
    the selector is not one-hot, this operation is still well defined.

    Note that when one_hot operations are used to precondition the selector
    operand to one_hot_sel, the XLS optimizer will try to determine when they
    are unnecessary and subsequently eliminate them.
  }];
  let arguments = (ins
    Xls_Bits:$selector,
    Variadic<Xls_BitsOrTuple>:$cases
  );
  let results = (outs
    Xls_BitsOrTuple:$result
  );
}

def Xls_PrioritySelOp : Xls_Op<"priority_sel", [
  Pure,
  ShapesAreConsistent<["cases", "default_value", "result"]>,
  Elementwise,
  Scalarizable]> {
  let summary = "Priority select";
  let description = [{
    Selects between operands based on a selector, choosing the highest-priority
    case if more than one case is selected. Each bit in the selector corresponds
    to a case, with the least significant bit corresponding to the first case
    and having the highest priority. If there are no bits in the selector set,
    no case is selected and the default value of 0 is chosen.

    See one_hot for an example of the one-hot selector invariant. Note that when
    the selector is not one-hot, this operation is still well defined.

    Note that when one_hot operations are used to precondition the selector
    operand to priority_sel, the XLS optimizer will try to determine when they
    are unnecessary and subsequently eliminate them.
  }];
  let arguments = (ins
    Xls_Bits:$selector,
    Variadic<Xls_BitsOrTuple>:$cases,
    Xls_BitsOrTuple:$default_value
  );
  let results = (outs
    Xls_BitsOrTuple:$result
  );
  let assemblyFormat = [{
    $selector `in` ` ` `[` $cases `]` `else` $default_value attr-dict
    `:` `(` type($selector) `,` `[` type($cases) `]` `,`
        type($default_value) `)` `->` type($result)
  }];
}

// Invoke is just a func.CallOp.

def Xls_MapOp : Xls_Op<"map", []> {
  let summary = "Map a function over an array";
  let description = [{
    Applies a function to the elements of an array and returns the result as an
    array.
  }];
  let arguments = (ins
    Xls_ArrayType:$operand,
    FlatSymbolRefAttr:$to_apply
  );
  let results = (outs
    Xls_ArrayType:$result
  );
}

def Xls_YieldOp : Xls_Op<"yield", [
  Pure,
  ReturnLike,
  Terminator,
  DeclareOpInterfaceMethods<LiteralMemberOpInterface>
]> {
  let summary = "for return op";
  let description = [{
    Yields an SSA value from the enclosing LiteralOp, ForOp, EprocOp, or
    SprocOp region.
  }];

  let arguments = (ins Variadic<AnyType>:$results);

  let assemblyFormat = "attr-dict ($results^ `:` type($results))?";

  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, ::ValueRange{});
    }]>
  ];
}

def Xls_ForOp : Xls_Op<"for", [
  IsolatedFromAbove,
  SingleBlockImplicitTerminator<"YieldOp">,
  Pure,
  AttrSizedOperandSegments,
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmBlockArgumentNames"]>]> {
 let summary = "Region-based fixed trip count loop";
 let description = [{
   for invokes the region trip_count times.

   The region is passed carry and invariant arguments. The region must yield
   carried values.

   This is an easier compiler target than CountedForOp and will be lowered into
   a CountedForOp.
 }];
 let arguments = (ins
    Variadic<Xls_BitsOrTuple>:$inits,
    Variadic<Xls_Bits>:$invariants,
    I64Attr:$trip_count
  );
  let results = (outs
    Variadic<Xls_BitsOrTuple>:$results
  );
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `inits` `(` $inits `)` `invariants` `(` $invariants `)` regions
    prop-dict attr-dict `:` functional-type(operands, results)
  }];
}

def Xls_CountedForOp : Xls_Op<"counted_for",
    [CallOpInterface, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Invokes a fixed-trip count loop";
  let description = [{
    counted_for invokes the function body trip_count times, passing loop-carried
    data that starts with value init.

    The first argument passed to body is the induction variable -- presently,
    the induction variable always starts at zero and increments by stride after
    every trip.

    The second argument passed to body is the loop-carry data. The return type
    of body must be the same as the type of the init loop carry data. The value
    returned from the last trip is the result of the counted_for expression.

    All subsequent arguments passed to body are passed from invariant_args; e.g.
    if there are two members in invariant_args those values are passed as the
    third and fourth arguments.

    Therefore body should have a signature that matches the following:

        body(i, loop_carry_data[, invariant_arg0, invariant_arg1, ...])

    Note that we currently inspect the body function to see what type of
    induction variable (i above) it accepts in order to pass an i value of that
    type.
  }];
  let arguments = (ins
    Xls_BitsOrTuple:$init,
    Variadic<Xls_Bits>:$invariant_args,
    I64Attr:$trip_count,
    FlatSymbolRefAttr:$to_apply,
    DefaultValuedOptionalAttr<I64Attr, "1">:$stride
  );
  let results = (outs
    Xls_BitsOrTuple:$result
  );

  let extraClassDeclaration = [{
    // Get the argument operands to the called function.
    operand_range getArgOperands() {
      return {arg_operand_begin(), arg_operand_end()};
    }
    mlir::MutableOperandRange getArgOperandsMutable() {
      return getInvariantArgsMutable();
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    // Return the callee of this operation.
    mlir::CallInterfaceCallable getCallableForCallee() {
      return getToApplyAttr();
    }
    // Set the callee from the callable.
    void setCalleeFromCallable(mlir::CallInterfaceCallable callee);

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

//===----------------------------------------------------------------------===//
// Sequencing operations
//===----------------------------------------------------------------------===//

def Xls_AfterAllOp : Xls_Op<"after_all", [
  Pure,
  DeclareOpInterfaceMethods<LiteralMemberOpInterface>
]> {
  let summary = "Constructs partial orderings among channel operations";
  let description = [{
    Used to construct partial orderings among channel operations.

    after_all can consume an arbitrary number of token operands including zero.
  }];
  let arguments = (ins
    Variadic<Xls_TokenType>:$inputs
  );
  let results = (outs
    Xls_TokenType:$result
  );
  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, TokenType::get($_builder.getContext()), ::ValueRange{});
    }]>
  ];
  let extraClassDeclaration = [{
    bool isPermissibleInsideLiteral() {
      // xls.after_all is only permissible inside literal regions if it is
      // used to create a new token with no prior dependencies.
      return getOperands().empty();
    }
  }];
  let assemblyFormat = [{
    $inputs attr-dict
    `:` custom<VariadicSameOperandsAndResultType>(
        ref($inputs), type($inputs), type($result))
  }];
}

//===----------------------------------------------------------------------===//
// Constant operation
//===----------------------------------------------------------------------===//

def Xls_ConstantTensorOp : Xls_Op<"constant_tensor", [ConstantLike, Pure]> {
  let summary = "Constant tensor operation";
  let description = [{
    Produces an output from a constant value.
  }];
  let arguments = (ins
    ElementsAttr:$value
  );
  let results = (outs
    StaticShapeTensorOf<[AnySignlessInteger, AnyFloat]>:$result
  );
  let hasFolder = 1;
}

def Xls_ConstantScalarOp : Xls_Op<"constant_scalar", [
  ConstantLike,
  Pure,
  DeclareOpInterfaceMethods<LiteralMemberOpInterface>
]> {
  let summary = "Constant scalar operation";
  let description = [{
    Produces an output from a constant value.
  }];
  let arguments = (ins
    AnyAttr:$value
  );
  let results = (outs
    Xls_ScalarBits:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::IntegerType":$type, "int32_t":$value), [{
      $_state.addTypes(type);
      $_state.addAttribute("value", $_builder.getI32IntegerAttr(value));
    }]>,
    OpBuilder<(ins "int32_t":$value), [{
      // Shorthand for I32.
      $_state.addTypes($_builder.getI32Type());
      $_state.addAttribute("value", $_builder.getI32IntegerAttr(value));
    }]>
  ];
  let hasFolder = 1;
}

def Xls_LiteralOp : Xls_Op<"literal", [
  ConstantLike,
  Pure,
  IsolatedFromAbove,
  SingleBlockImplicitTerminator<"YieldOp">
]> {
  let summary = "Complex Literal";
  let description = [{
    Produces a complex (non-bits) constant value from a region containing
    simple constants or tuple/array construction operations.

    The initializer region must be terminated by a `xls.yield` op, which returns
    the constructed value.

    Besides this yield, only the following operations are permissible inside
    the initializer region:

    - `xls.constant_scalar`
    - `xls.after_all` (with no operands)
    - `xls.tuple`
    - `xls.array`

    The `LiteralMemberOpInterface` interface is used to determine if a given
    incarnation of an operation is permissible inside a literal region.
  }];
  let regions = (region
    SizedRegion<1>:$initializer
  );
  let results = (outs
    Xls_BitsOrTuple:$result
  );
  let hasRegionVerifier = 1;
  let extraClassDeclaration = [{
    Block &getInitializerBlock() {
      return getInitializer().front();
    }
  }];
  let assemblyFormat = [{
    attr-dict `:` type($result) $initializer
  }];
}

//===----------------------------------------------------------------------===//
// DSLX operations
//===----------------------------------------------------------------------===//

def Xls_ImportDslxFilePackageOp : Xls_Op<"import_dslx_file_package", [
  Symbol,
  SymbolName,
  SymbolVisibility
]> {
  let summary = "DSLX package import operation";
  let description = [{
    Represents importing a DSLX file package into the current package. The
    symbol name is used to refer to the imported package.

    This doesn't define which function to load or exposes symbols, instead it
    just represents a translate time loading of the DSLX module.  Template
    instantiations need to be handled inside the file itself.
  }];
  let arguments = (ins
    StrAttr:$filename,
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility
    // TODO(jpienaar): Expand to include search paths, define symbols etc.
  );
  let assemblyFormat = [{
    $filename `as` $sym_name prop-dict attr-dict
  }];
  let extraClassDeclaration = [{
    // Imports can always be discarded if they are not used.
    bool canDiscardOnUseEmpty() const { return true; }
  }];
}

def Xls_CallDslxOp : Xls_Op<"call_dslx", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Call DSLX function";
  let description = [{
    This is an "unfactored" form of calling a DSLX function that is a combined
    package import and function call. The combined op is useful to enable
    inserting calls locally without needing to add the import at Module level.
    It is meant to be factored as part of lowering to XLS proper to reduce
    import overhead.
  }];
  let arguments = (ins
    StrAttr:$filename,
    StrAttr:$function,
    Variadic<AnyType>:$operands,
    UnitAttr:$is_pure,
    UnitAttr:$is_vector_call
    // TODO(jpienaar): Expand to include search paths, define symbols etc.
  );
  let results = (outs AnyType);
  let assemblyFormat = [{
    $filename `:` $function `(` $operands `)` prop-dict attr-dict
    `:` functional-type($operands, results)
  }];
}

def Xls_ExportDslxOp : Xls_Op<"export_dslx", []> {
  let summary = "Export DSLX function as top";
  let description = [{
    Exports a DSLX function as a top level function in this module.

    This should be used for wrapping a DSLX function as a module, as opposed to
    wrapping it:

    INCORRECT:
      xls.import_dslx_file_package @pkg "path/to/dslx.x"
      func.func private @extern(f32, f32) -> f32 attribute {xls.linkage = ...}
      func.func @main(%arg0: f32, %arg1: f32) -> f32 {
        %0 = func.call @extern(%arg0, %arg1)
        return %0 : f32
      }

    CORRECT:
      xls.import_dslx_file_package @pkg "path/to/dslx.x"
      xls.export_dslx @main <@pkg : "myfunc"> : (f32, f32) -> f32

    The incorrect version will result in a top function whose argument names
    are not the same as the DSLX function unless their locations are perfectly
    (hand) crafted.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Xls_TranslationLinkage:$linkage
  );
  // Note that the linkage, as an attribute, has an implicit type. So the parser
  // will accept `#xls.translation_linkage<...> : (f32) -> f32` as a valid
  // attribute.
  let assemblyFormat = [{
    $sym_name $linkage attr-dict
  }];
}

// TODO(jpienaar): Add variant that has string literal.

//===----------------------------------------------------------------------===//
// Elaborated procs
//===----------------------------------------------------------------------===//
//
// Elaborated procs are a form of lowered proc that has its channels "baked in"
// and cannot spawn new procs. Trees of procs can be lowered to eprocs.
def Xls_EprocOp : Xls_Op<"eproc", [
  Symbol,
  SymbolName,
  SymbolVisibility,
  SingleBlockImplicitTerminator<"YieldOp">,
  IsolatedFromAbove,
  DeclareOpInterfaceMethods<XlsRegionOpInterface>,
  // Callable as it contains calls so should participate in the CallGraph.
  CallableOpInterface
]> {
  let summary = "Elaborated proc";
  let description = [{
    This is a recurrent function with a constant initial state.

    The function is called with one or more arguments, the current state. The
    function returns the new state. The number of results must equal the number
    of arguments. The function runs indefinitely.

    An eproc may communicate with the outside world via channels. Channels
    are declared within eprocs and are referenced by symbol name.

    Elaborated procs differ to Procs in that they have their channels "baked in"
    and cannot spawn new procs. Trees of procs can be lowered to eprocs.

    The initial state is always the all-zeroes constant, denoted using the
    keyword "zeroinitializer". This makes the initial state explicit to the
    reader as well as enabling extension to more complex initial states in the
    future without complicating the grammar.

    If `discardable` is true, the eproc may be discarded if it is not used.

    The `min_pipeline_stages` attribute has the same meaning as in SprocOp. See
    SprocOp for more details.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    UnitAttr:$discardable,
    OptionalAttr<I64Attr>:$min_pipeline_stages,
    DefaultValuedAttr<Xls_IoConstraintsAttr, "::llvm::ArrayRef<IoConstraintAttr>{}">:$io_constraints
  );
  let regions = (region
    SizedRegion<1>:$body
  );
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::Block::BlockArgListType getStateArguments() {
      return getBody().getArguments();
    }
    ::mlir::ValueRange getYieldedArguments() {
      return getBody().getBlocks().front().getTerminator()->getOperands();
    }
    mlir::Region* getCallableRegion() {
      return &getBody();
    }
    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() {
      return {};
    }
    llvm::ArrayRef<::mlir::Type> getResultTypes() {
      return {};
    }
    bool canDiscardOnUseEmpty() { return getDiscardable(); }

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

def Xls_ChanOp : Xls_Op<"chan", [
  Symbol,
  SymbolName,
  SymbolVisibility,
  // While a channel isn't theoretically "callable", it is referred to by sends
  // an receives in enough of a "call-like" way to participate in the CallGraph.
  CallableOpInterface]> {
  let summary = "Channel";
  let description = [{
    A channel is a unidirectional FIFO queue of values. Channels are declared
    at global scope and are referenced by symbol name. Channels carry values of
    a single type.

    Channels are named symbols so that they can be referenced by external procs.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    TypeAttr:$type,
    OptionalAttr<Xls_FifoConfig>: $fifo_config,
    OptionalAttr<Xls_FlopKindAttr>: $input_flop_kind,
    OptionalAttr<Xls_FlopKindAttr>: $output_flop_kind,
    DefaultValuedAttr<BoolAttr, "true">:$send_supported,
    DefaultValuedAttr<BoolAttr, "true">:$recv_supported
  );
  let assemblyFormat = [{
    $sym_name prop-dict attr-dict `:` $type
  }];
  let extraClassDeclaration = [{
    // Channels can always be discarded if they are not used.
    bool canDiscardOnUseEmpty() const { return true; }

    mlir::Region* getCallableRegion() {
      return nullptr;
    }
    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() {
      return {};
    }
    llvm::ArrayRef<::mlir::Type> getResultTypes() {
      return {};
    }

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

def Xls_InstantiateEprocOp : Xls_Op<"instantiate_eproc", [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Instantiates an eproc";
  let description = [{
    Instantiates an eproc, binding the channels the eproc sends and receives on
    to the given "global" channels.

    "global" channels are channels that will be bound to the eproc's channels.
    "local" channels are those channels that the eproc already uses.

    During instantiation, the eproc will be cloned, and references to the local
    channels will be replaced with references to the global channels. The
    original eproc will be removed after instantiation.

    `name` is the name of the instantiated eproc. If not specified, the
    original eproc's name is used. Both are used as a hint; the final name may
    require suffixing to avoid collisions.
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$eproc,
    FlatSymbolRefArrayAttr:$global_channels,
    FlatSymbolRefArrayAttr:$local_channels,
    OptionalAttr<StrAttr>:$name
  );
  let assemblyFormat = [{
    $eproc (`as` $name^)?
    custom<ZippedSymbols>($global_channels, $local_channels) attr-dict
  }];
}

def Xls_InstantiateExternEprocOp : Xls_Op<"instantiate_extern_eproc", []> {
  let summary = "Binds an externally defined eproc";
  let description = [{
    Binds channels to an eproc that is defined externally to this module.

    This functions similarly to the `xls.instantiate_eproc` op, except that:
      1) The eproc definition is not available in this module and so it is
         referred to by string, not a symbol.
      2) Instead of binding global channels to local channels, it binds global
         channels to the boundary channel names of the target eproc.

    The target eproc is referred to by an opaque string. The interpretation of
    this string is left to the user.

    `name` is the name of the instantiated eproc. If not specified, the
    original eproc's name is used. Both are used as a hint; the final name may
    require suffixing to avoid collisions.
  }];
  let arguments = (ins
    StrAttr:$eproc_name,
    FlatSymbolRefArrayAttr:$global_channels,
    StrArrayAttr:$boundary_channel_names,
    OptionalAttr<StrAttr>:$name
  );
  let assemblyFormat = [{
    $eproc_name (`as` $name^)?
    custom<ZippedSymbols>($global_channels, $boundary_channel_names) attr-dict
  }];
}

def Xls_NextValueOp : Xls_Op<"next_value", [Pure, SameVariadicOperandSize]> {
  let summary = "Selects the next value to yield for eproc";
  let description = [{
    The next_value op represents, if feeding into a yield of a elaborated proc,
    the selected next value to yield. It consists of pairs of values, where the
    first value is the predicate and the second value is the value to yield if
    the predicate is true. The operation assumes that the predicates are
    disjoint at runtime (only one may be true).

    This opereation has no semantics and can be deleted if it does not feed
    directly into a xls.yield op.
  }];
  let arguments = (ins
    Variadic<I1>:$predicates,
    Variadic<Xls_BitsOrTupleOrToken>:$values
  );
  let results = (outs
    Xls_BitsOrTupleOrToken:$result
  );
  let hasVerifier = true;
  let assemblyFormat = [{
    custom<NextValuePair>($predicates, $values) attr-dict
    `:` functional-type($values, results)
  }];
}

//===----------------------------------------------------------------------===//
// Structured procs
//===----------------------------------------------------------------------===//

def Xls_SchanType : Xls_Type<"Schan", []> {
  let summary = "structured channel";
  let mnemonic = "schan";
  let parameters = (ins
    TypeParameter<"::mlir::Type", "Underlying type">:$element_type,
    TypeParameter<"bool", "Direction is input?">:$is_input
  );
  let assemblyFormat = [{
    `<` $element_type `,` custom<InOutSpecifier>($is_input) `>`
  }];
  let extraClassDeclaration = [{
    bool getIsOutput() const { return !getIsInput(); }
  }];
}

def Xls_SchanOp : Xls_Op<"schan", [Pure, HasParent<"SprocOp">]> {
  let summary = "structured channel declaration";
  let description = [{
    Declares a structured channel. Returns the out and in channels. The first
    result is the out (sender) channel, the second is the in (receiver) channel.
  }];
  let arguments = (ins
    StrAttr:$name,
    TypeAttr:$type,
    OptionalAttr<Xls_FifoConfig>: $fifo_config,
    OptionalAttr<Xls_FlopKindAttr>: $input_flop_kind,
    OptionalAttr<Xls_FlopKindAttr>: $output_flop_kind
  );
  let results = (outs
    Xls_SchanType:$out,
    Xls_SchanType:$in
  );
  let hasCustomAssemblyFormat = 1;
  let builders = [
    OpBuilder<(ins "::mlir::StringRef":$name, "::mlir::Type":$element_type), [{
      auto inChanTy = SchanType::get($_builder.getContext(), element_type, /*isInput=*/true);
      auto outChanTy = SchanType::get($_builder.getContext(), element_type, /*isInput=*/false);
      // TODO(jpienaar): Remove unecessary default args once they are generated automatically.
      build($_builder, $_state, ::mlir::TypeRange{outChanTy, inChanTy}, name,
        element_type, /*fifo_config=*/nullptr, /*input_flop_kind=*/nullptr,
        /*output_flop_kind=*/nullptr);
    }]>
  ];
}

def Xls_SprocOp : Xls_Op<"sproc", [
  Symbol,
  SymbolName,
  SymbolVisibility,
  SingleBlockImplicitTerminator<"YieldOp">,
  IsolatedFromAbove,
  CallableOpInterface,
  DeclareOpInterfaceMethods<XlsRegionOpInterface>,
]> {
  let summary = "Structured proc";
  let description = [{
    Structured procs are a high-level form of proc that can be lowered to eprocs.
    Eprocs resemble the XLS-IR proc representation, where Sprocs resemble the
    DSLX proc representation.

    Sprocs look like functions that take structured channels, Schans.
    Schans are unidirectional typed FIFOs with their direction baked in.

    Within the Sproc are two regions, the "spawns" and "next" regions. The spawns
    region contains Schan declarations and "spawns" of other Sprocs. The only way
    to create an Sproc is to spawn another Sproc.

    Sprocs may be marked as "top" if they populate the `boundary_channels`
    list per argument.

    In the latter case, boundary channels (used by XLS for tests etc) are
    created with the given names.

    The argument channels are available within the spawns region, and new
    channels may be declared within the spawns region. The spawns region yields
    channels to the next region; only channels yielded are available within the
    next region.

    Note that argument channels may be directly yielded and hence become
    available to the next region.

    The next region is the main body of the proc. It takes the channels yielded
    from the spawns region plus state arguments. It must yield the next state
    arguments.

    ```
    xls.sproc @myproc (%arg0: !xls.schan<i32, in>) {
      spawns {
        %mychan_in, %mychan_out = xls.schan<i32>("mychan")
        xls.spawn @myproc_child(%arg0, %mychan_out) : !xls.schan<i32, in>, !xls.schan<i32, out>
        xls.yield %mychan_in : !xls.schan<i32, in>
      }
      next (%chan0: !xls.schan<i32, in>, %state: i32) zeroinitializer {
        %0 = xls.srecv %chan0 : i32
        %1 = xls.add %0, %state : i32
        xls.yield %1 : i32
      }
    }
    ```

    The `min_pipeline_stages` attribute tracks the mininum number of pipeline
    stages that XLS must be given in order to have a chance of scheduling the
    proc. The default is 1, but some transforms guarantee that the proc will no
    longer schedule in one pipeline stage; for example:

      myop(...) -> xls.sblocking_receive(xls.ssend(...))

    The above transform will guarantee that the proc requires at least two
    pipeline stages.

    The min_pipeline_stages attribute is not intended to guarantee that the proc
    will schedule in the given number of pipeline stages, only that it is known
    that it will *not* schedule in fewer than the given number of pipeline
    stages.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    BoolAttr:$is_top,
    OptionalAttr<Xls_BoundaryChannelArrayAttr>:$boundary_channels,
    OptionalAttr<I64Attr>:$min_pipeline_stages
  );
  let regions = (region
    SizedRegion<1>:$spawns,
    SizedRegion<1>:$next
  );
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::ArrayRef<::mlir::BlockArgument> getStateArguments() {
      ::mlir::ArrayRef<::mlir::BlockArgument> args =
          getNext().getArguments();
      return args.drop_while([](::mlir::BlockArgument arg) {
        return ::mlir::isa<SchanType>(arg.getType());
      });
    }
    ::mlir::ValueRange getChannelArguments() {
      ::mlir::ArrayRef<::mlir::BlockArgument> args =
          getSpawns().getArguments();
      return args;
    }
    ::mlir::ValueRange getNextChannels() {
      ::mlir::ArrayRef<::mlir::BlockArgument> args =
          getNext().getArguments();
      return args.take_while([](::mlir::BlockArgument arg) {
        return ::mlir::isa<SchanType>(arg.getType());
      });
    }
    ::mlir::ValueRange getYieldedChannels() {
      if (getSpawns().empty() ||
          !getSpawns().getBlocks().front().mightHaveTerminator()) {
        return {};
      }
      return getSpawns().getBlocks().front().getTerminator()->getOperands();
    }
    ::mlir::ValueRange getYieldedArguments() {
      return getNext().getBlocks().front().getTerminator()->getOperands();
    }

    ::mlir::Region* getCallableRegion() {
      // Spawns is where the calls (spawns) are.
      return &getSpawns();
    }
    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() {
      return {};
    }
    ::llvm::ArrayRef<::mlir::Type> getResultTypes() {
      return {};
    }

    // Adds the given values to the yield op and the next region. Returns the
    // index of the first value in both the yield operands and the
    // getNextChannels().
    int64_t addYieldedChannels(ValueRange values) {
      Operation* yield = getSpawns().getBlocks().front().getTerminator();
      int64_t index = getNext().getNumArguments() - getStateArguments().size();
      yield->insertOperands(index, values);
      int64_t i = index;
      for (Value value : values) {
        getNext().insertArgument(i++, value.getType(), value.getLoc());
      }
      return index;
    }

    ::mlir::TypeRange getChannelArgumentTypes() {
      return getChannelArguments().getTypes();
    }

    bool canDiscardOnUseEmpty() { return !getIsTop(); }

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

def Xls_SpawnOp : Xls_Op<"spawn", [
  HasParent<"SprocOp">,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  CallOpInterface]> {
  let summary = "spawn sproc";
  let description = [{
    Spawns an sproc.

    `name_hint` is a hint for the name of the eproc that will be created by the
    elaboration pass for this SpawnOp.
  }];
  let arguments = (ins
    Variadic<Xls_SchanType>:$channels,
    SymbolRefAttr:$callee,
    OptionalAttr<StrAttr>:$name_hint
  );
  let assemblyFormat = [{
    $callee `(` operands `)` (`name_hint` `(` $name_hint^ `)`)?
    attr-dict `:` type(operands)
  }];
  let extraClassDeclaration = [{
    SprocOp resolveCallee(::mlir::SymbolTableCollection* symbolTable = nullptr);
    ExternSprocOp resolveExternCallee(::mlir::SymbolTableCollection* symbolTable = nullptr);

    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return getCallee();
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callable) {
      llvm_unreachable("setCalleeFromCallable is not supported");
    }
    ::mlir::Operation::operand_range getArgOperands() {
      return getChannels();
    }
    ::mlir::MutableOperandRange getArgOperandsMutable() {
      return getChannelsMutable();
    }
    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

def Xls_ExternSprocOp : Xls_Op<"extern_sproc", [
  Symbol,
  SymbolName,
  SymbolVisibility,
  CallableOpInterface
]> {
  let summary = "extern sproc";
  let description = [{
    Declares an sproc that is external to the current module. The sproc is
    spawnable by sprocs in the current module.

    The `boundary_channel_names` attribute is used to name each argument or
    result channel. These correspond to the `boundary_channel_names` on the
    target sproc (wherever it is defined). The `channel_types` attribute is used
    to specify the types of the channels.

    An `spawn` of a `extern_sproc` is lowered to an `instantiate_extern_eproc`
    op.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    StrArrayAttr:$boundary_channel_names,
    TypeArrayAttr:$channel_argument_types
  );
  let assemblyFormat = [{
    $sym_name custom<ChannelNamesAndTypes>(
        $boundary_channel_names, $channel_argument_types)
    prop-dict attr-dict
  }];
  let extraClassDeclaration = [{
    ::mlir::Region* getCallableRegion() {
      return nullptr;
    }
    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() {
      return {};
    }
    ::llvm::ArrayRef<::mlir::Type> getResultTypes() {
      return {};
    }
    bool canDiscardOnUseEmpty() { return true; }

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];
}

def Xls_SBlockingReceiveOp : Xls_Op<"sblocking_receive", []> {
  let summary = "structured blocking receive";
  let description = [{
    Receives a data value from a specified channel. The type of the data value
    is determined by the channel. An optional predicate value conditionally
    enables the receive operation. A blocking receive waits (or blocks) until
    valid data is present at the channel.

    If the predicate is false the data values in the result are zero-filled.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    Xls_SchanType:$channel,
    Optional<I1>:$predicate
  );
  let results = (outs
    Xls_TokenType:$tkn_out,
    Xls_BitsOrTuple:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$token, "::mlir::Value":$channel), [{
      Type element_type = cast<SchanType>(channel.getType()).getElementType();
      build($_builder, $_state, token.getType(), element_type, token, channel, nullptr);
    }]>,
    OpBuilder<(ins "::mlir::Value":$channel), [{
      ::mlir::Value token = AfterAllOp::create($_builder, $_builder.getUnknownLoc());
      Type element_type = cast<SchanType>(channel.getType()).getElementType();
      build($_builder, $_state, token.getType(), element_type, token, channel, nullptr);
    }]>
  ];
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Xls_SNonblockingReceiveOp : Xls_Op<"snonblocking_receive", []> {
  let summary = "structured nonblocking receive";
  let description = [{
    Receives a data value from a specified channel. The type of the data value
    is determined by the channel. An optional predicate value conditionally
    enables the receive operation. Compared to a blocking receive, a
    non-blocking receive has an additional entry in its return tuple of type
    bits[1] denoting whether the data read is valid.

    If the predicate is false the data values in the result are zero-filled.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    Xls_SchanType:$channel,
    Optional<I1>:$predicate
  );
  let results = (outs
    Xls_TokenType:$tkn_out,
    Xls_BitsOrTuple:$result,
    I1:$valid
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$token, "::mlir::Value":$channel), [{
      Type element_type = cast<SchanType>(channel.getType()).getElementType();
      build($_builder, $_state, token.getType(), element_type, $_builder.getI1Type(),  token, channel, nullptr);
    }]>,
    OpBuilder<(ins "::mlir::Value":$channel), [{
      ::mlir::Value token = AfterAllOp::create($_builder, $_builder.getUnknownLoc());
      Type element_type = cast<SchanType>(channel.getType()).getElementType();
      build($_builder, $_state, token.getType(), element_type, $_builder.getI1Type(), token, channel, nullptr);
    }]>
  ];
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Xls_SSendOp : Xls_Op<"ssend", []> {
  let summary = "structured send";
  let description = [{
    Sends data to a specified channel. The type of the data values is determined
    by the channel. An optional predicate value conditionally enables the send
    operation.

    The type of data must match the type supported by the channel.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    Xls_BitsOrTuple:$data,
    Xls_SchanType:$channel,
    Optional<I1>:$predicate
  );
  let results = (outs
    Xls_TokenType:$result
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$token, "::mlir::Value":$value, "::mlir::Value":$channel), [{
      build($_builder, $_state, token.getType(), token, value, channel, nullptr);
    }]>,
    OpBuilder<(ins "::mlir::Value":$value, "::mlir::Value":$channel), [{
      ::mlir::Value token = AfterAllOp::create($_builder, $_builder.getUnknownLoc());
      build($_builder, $_state, token.getType(), token, value, channel, nullptr);
    }]>
  ];

  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Xls_TraceOp : Xls_Op<"trace", [TensorArrayTypeFungible,
                                   AttrSizedOperandSegments,
                                   PredicatableOpInterface]> {
  let summary = "trace";
  let description = [{
    Emits a trace event. This is an undocumented XLS node.

    It takes a format string and a list of arguments. The format string uses
    `{}` placeholders for the arguments.

    The verbosity is a number that is used to filter trace events.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    Optional<I1>:$predicate,
    Variadic<Xls_BitsOrTuple>:$args,
    StrAttr:$format,
    DefaultValuedAttr<I64Attr, "0">:$verbosity
  );
  let results = (outs
    Xls_TokenType:$tkn_out
  );
  let assemblyFormat = [{
    $tkn `,` ($predicate^ `,`)? $format (`(` $args^ `)`
    `:` type($args))? (`verbosity` $verbosity^)? attr-dict
  }];
  let extraClassDeclaration = [{
    ::mlir::Value getCondition() {
      return getPredicate();
    }
    void setCondition(::mlir::Value condition) {
      getPredicateMutable().assign(condition);
    }
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$token, "::mlir::Value":$predicate,
                   "::llvm::StringRef":$format,
                    CArg<"::mlir::ValueRange", "{}">:$args,
                    CArg<"int", "0">:$verbosity), [{
      build($_builder, $_state, token, predicate, args, $_builder.getStringAttr(format), $_builder.getI64IntegerAttr(verbosity));
    }]>,
    OpBuilder<(ins "::mlir::Value":$token,
                    "::llvm::StringRef":$format,
                    CArg<"::mlir::ValueRange", "{}">:$args,
                    CArg<"int", "0">:$verbosity), [{
      build($_builder, $_state, token, nullptr, args, $_builder.getStringAttr(format), $_builder.getI64IntegerAttr(verbosity));
    }]>,
    OpBuilder<(ins "::llvm::StringRef":$format,
                    CArg<"::mlir::ValueRange", "{}">:$args,
                    CArg<"int", "0">:$verbosity), [{
      ::mlir::Value token = AfterAllOp::create($_builder, $_builder.getUnknownLoc());
      build($_builder, $_state, token, nullptr, args, $_builder.getStringAttr(format), $_builder.getI64IntegerAttr(verbosity));
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// Other side-effecting operations
//===----------------------------------------------------------------------===//

def Xls_AssertOp : Xls_Op<"assert"> {
  let summary = "assert";
  let description = [{
    Emits an assert event.

    It takes a token, a condition, a message, and an optional label.
    The assert triggers if the condition is false. If present, the label must
    not be empty; omit it instead.
  }];
  let arguments = (ins
    Xls_TokenType:$tkn,
    I1:$condition,
    StrAttr:$message,
    OptionalAttr<StrAttr>:$label
  );
  let results = (outs
    Xls_TokenType:$tkn_out
  );
  let assemblyFormat = [{
    $tkn `,` $condition `,` $message (`,` $label^)? attr-dict
  }];
  let hasVerifier = 1;
}

def Xls_CoverOp : Xls_Op<"cover"> {
  let summary = "Records every time the condition evaluates to true";
  let description = [{
    Records the number of times the given 'condition' evaluates to true. When
    lowered to SystemVerilog, the optional 'label' becomes an identifier that
    should be unique within the scope of emission, though uniqueness is not
    enforced by either MLIR or XLS. If present, the label must not be empty;
    omit it instead.

    The op has no return value, which is noteworthy for two reasons: (1) Unlike
    `xls.assert`, `xls.cover` does not take a token input and does not produce a
    token output. (2) In XLS IR, the op returns an empty tuple but does so only
    because there is no other way to express "no return value" type. This design
    is more idiomatic in MLIR, at the cost of a small structural difference from
    XLS IR.
  }];
  let arguments = (ins
    I1:$condition,
    OptionalAttr<StrAttr>:$label
  );
  let assemblyFormat = [{
    $condition (`,` $label^)? attr-dict
  }];
  let hasVerifier = 1;
}

def Xls_GateOp :
  Xls_Op<"gate", [
    ShapesAreConsistent<["data", "result"]>,
    Elementwise,
    Scalarizable,
]> {
  let summary = "Gates an arbitrarily-typed value based on a condition";
  let description = [{
    The result of the operation is the data operand if the condition is true,
    otherwise the result is a zero value of the type of the data operand
    (i.e., the value is gated off).

    A helpful mnemonic is to think of this as analogous to an AND gate: if the
    condition is true, the value passes through, otherwise it's zeroed.

    This operation intended for use in operand gating for power reduction.

    The operation is considered side-effecting to prevent removal of the operation
    when the gated result (condition is false) is not observable. The 'side-effect'
    of this operation is the effect it can have on power consumption.
  }];
  let arguments = (ins
    I1:$condition,
    Xls_BitsOrTuple:$data
  );
  let results = (outs
    Xls_BitsOrTuple:$result
  );
  let assemblyFormat = [{
    $condition `,` $data attr-dict `:` functional-type(operands, results)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$condition, "::mlir::Value":$data), [{
      build($_builder, $_state, data.getType(), condition, data);
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// Block-level operations
//
// These ops correspond to the XLS IR Block-level constructs: input/output ports
// and pipeline registers. In XLS, a Block is an RTL-level representation
// (Verilog module) with explicit ports and registers. Procs/Functions are
// lowered to Blocks during codegen.
//===----------------------------------------------------------------------===//

def Xls_RegisterOp : Xls_Op<"register", [
  Symbol,
  SymbolName,
  SymbolVisibility
]> {
  let summary = "Declares a hardware register";
  let description = [{
    Declares a named hardware register with a given type and optional reset
    value. Registers are referenced by `register_read` and `register_write`
    operations via their symbol name.

    This is analogous to the XLS IR `reg` declaration within a Block:
      `reg foo(bits[32], reset_value=42)`

    Example:
    ```mlir
    xls.register @foo : i32
    xls.register @bar <reset_value = 42 : i32> : i32
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    TypeAttr:$type,
    OptionalAttr<AnyAttr>:$reset_value
  );
  let assemblyFormat = [{
    $sym_name prop-dict attr-dict `:` $type
  }];
  let extraClassDeclaration = [{
    // Register declarations use symbol references, which aren't tracked by
    // use-def chains. Returning false prevents DCE from removing registers
    // that are still referenced by register_read/register_write ops.
    bool canDiscardOnUseEmpty() const { return false; }
  }];
}

def Xls_BlockOutputOp : Xls_Op<"block_output", [
  Pure,
  ReturnLike,
  Terminator,
  HasParent<"BlockOp">
]> {
  let summary = "Terminates a block, specifying output port values";
  let description = [{
    Terminates the body of an `xls.block` op. Each operand corresponds to an
    output port of the block. The number and types of operands must match the
    block's declared output ports.

    Example:
    ```mlir
    xls.block_output %val : i32
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$outputs);

  let assemblyFormat = "attr-dict ($outputs^ `:` type($outputs))?";

  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, ::ValueRange{});
    }]>
  ];
}

def Xls_BlockOp : Xls_Op<"block", [
  Symbol,
  SymbolName,
  SymbolVisibility,
  SymbolTable,
  SingleBlockImplicitTerminator<"BlockOutputOp">,
  IsolatedFromAbove,
  RegionKindInterface,
  HasOnlyGraphRegion,
  DeclareOpInterfaceMethods<XlsRegionOpInterface>,
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmBlockArgumentNames"]>
]> {
  let summary = "Hardware block (RTL module)";
  let description = [{
    Represents an XLS IR Block - an RTL-level hardware module with explicit
    input/output ports, clock, and pipeline registers.

    Clock is metadata only (not a value in the IR). Reset is a real `i1` block
    argument (always arg 0 when present). Data input ports follow as the
    remaining block arguments.  `function_type` and `input_names` describe
    only the data ports.

    Output ports are represented by the `xls.block_output` terminator's
    operands (named via `output_names`).

    Registers are declared inside the body using `xls.register` and accessed
    via `xls.register_read` / `xls.register_write`.

    Example:
    ```mlir
    xls.block @pipeline[clock: "clk", reset: %rst](
        %a : i32) -> (%out : i32) {
      xls.register @state <reset_value = 0 : i32> : i32
      %q = xls.register_read @state : i32
      %sum = xls.add %a, %q : i32
      xls.register_write @state, %sum reset %rst : i32
      xls.block_output %sum : i32
    }
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    TypeAttrOf<FunctionType>:$function_type,
    StrArrayAttr:$input_names,
    StrArrayAttr:$output_names,
    OptionalAttr<StrAttr>:$clock_name,
    OptionalAttr<StrAttr>:$reset_name,
    OptionalAttr<BoolAttr>:$reset_asynchronous,
    OptionalAttr<BoolAttr>:$reset_active_low
  );
  let regions = (region
    SizedRegion<1>:$body
  );
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    // Returns true if this block has a reset port.
    bool hasReset() { return getResetName().has_value(); }

    // Returns the reset value (block arg 0). Only valid when hasReset().
    ::mlir::Value getResetValue() {
      assert(hasReset());
      return getBody().getArgument(0);
    }

    // Returns the data port arguments (skipping reset arg if present).
    ::mlir::Block::BlockArgListType getDataPortArguments() {
      unsigned offset = hasReset() ? 1 : 0;
      return getBody().getArguments().drop_front(offset);
    }

    ::mlir::ValueRange getOutputValues() {
      return getBody().getBlocks().front().getTerminator()->getOperands();
    }
    bool canDiscardOnUseEmpty() const { return false; }

    // Get the data port types from the function type (excludes reset).
    ::llvm::ArrayRef<::mlir::Type> getInputTypes() {
      return getFunctionType().getInputs();
    }
    ::llvm::ArrayRef<::mlir::Type> getOutputTypes() {
      return getFunctionType().getResults();
    }
  }];
}



def Xls_RegisterReadOp : Xls_Op<"register_read", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Reads the current value of a hardware register";
  let description = [{
    Reads the output value of a named hardware register. The register must be
    declared with `xls.register`. The result type must match the register's
    type.

    This corresponds to the XLS IR `register_read` node:
      `foo_q: bits[32] = register_read(register=foo)`

    Example:
    ```mlir
    %val = xls.register_read @foo : i32
    ```
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$reg
  );
  let results = (outs
    Xls_BitsOrTuple:$result
  );
  let assemblyFormat = [{
    $reg attr-dict `:` type($result)
  }];
}

def Xls_RegisterWriteOp : Xls_Op<"register_write", [
  AttrSizedOperandSegments,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Writes a value to a hardware register";
  let description = [{
    Writes a data value to a named hardware register. The register must be
    declared with `xls.register`. An optional `load_enable` operand (i1)
    conditionally enables the write. An optional `reset` operand (i1) triggers
    the register's reset behavior.

    This corresponds to the XLS IR `register_write` node:
      `foo_d: () = register_write(data, register=foo, load_enable=le, reset=rst)`

    Example:
    ```mlir
    xls.register_write @foo, %data : i32
    xls.register_write @foo, %data load_enable %le : i32
    xls.register_write @foo, %data reset %rst : i32
    xls.register_write @foo, %data load_enable %le reset %rst : i32
    ```
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$reg,
    Xls_BitsOrTuple:$data,
    Optional<I1>:$load_enable,
    Optional<I1>:$reset
  );
  let assemblyFormat = [{
    $reg `,` $data (`load_enable` $load_enable^)? (`reset` $reset^)?
    attr-dict `:` type($data)
  }];
}

def Xls_BlockInstantiateOp : Xls_Op<"block_instantiate", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  AttrSizedOperandSegments]> {
  let summary = "Instantiates another block within the current block";
  let description = [{
    Instantiates another `xls.block` within the current block body. Operands
    are positionally mapped to the instantiated block's data input ports, and
    results are positionally mapped to its output ports.

    This corresponds to the XLS IR `instantiation` declaration plus all
    associated `instantiation_input` and `instantiation_output` nodes, bundled
    into a single op.

    The `inst_name` string identifies this instantiation (used in the XLS IR
    output). The `block` symbol references the `xls.block` being instantiated.

    Example:
    ```mlir
    %x, %y = xls.block_instantiate "inst" @child(%a, %b) : (i32, i32) -> (i32, i32)
    ```
  }];
  let arguments = (ins
    StrAttr:$inst_name,
    FlatSymbolRefAttr:$callee,
    Variadic<AnyType>:$inputs,
    Optional<I1>:$reset
  );
  let results = (outs
    Variadic<AnyType>:$outputs
  );
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Xls_FifoInstantiateOp : Xls_Op<"fifo_instantiate", []> {
  let summary = "Instantiates a FIFO within the current block";
  let description = [{
    Instantiates an abstract FIFO within the current block body. The FIFO has
    fixed input ports (push_data, push_valid, rst) and output ports
    (push_ready, pop_data, pop_valid). Additional handshake ports (pop_ready)
    are provided as inputs.

    This corresponds to the XLS IR `instantiation` declaration with
    `kind=fifo`, plus all associated `instantiation_input` and
    `instantiation_output` nodes, bundled into a single op.

    The `inst_name` string identifies this instantiation.  The `data_type`
    attribute records the FIFO element type. FIFO configuration attributes
    (`depth`, `bypass`, `register_push_outputs`, `register_pop_outputs`)
    mirror the XLS `FifoConfig`.

    Inputs are ordered: push_data, push_valid, pop_ready, rst.
    Outputs are ordered: push_ready, pop_data, pop_valid.

    Example:
    ```mlir
    %push_ready, %pop_data, %pop_valid =
      xls.fifo_instantiate "my_fifo"(%push_data, %push_valid, %pop_ready, %rst)
        {depth = 10, bypass = false, register_push_outputs = false,
         register_pop_outputs = false}
        : (i32, i1, i1, i1) -> (i1, i32, i1)
    ```
  }];
  let arguments = (ins
    StrAttr:$inst_name,
    TypeAttr:$data_type,
    I64Attr:$depth,
    BoolAttr:$bypass,
    BoolAttr:$register_push_outputs,
    BoolAttr:$register_pop_outputs,
    OptionalAttr<StrAttr>:$channel_name,
    Variadic<AnyType>:$inputs
  );
  let results = (outs
    Variadic<AnyType>:$outputs
  );
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Lowering internal operations
//===----------------------------------------------------------------------===//

def VectorizedCallOp : Xls_Op<"vectorized_call",
    [CallOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "vectorized call operation";
  let description = [{
    Represents a call to a function taking scalar types and returning scalar
    types, but where the call is vectorized. The types of the callee are scalar
    but the types of the operands and results of this operation are vectorized.

    Example:

    ```mlir
    %0 = xls.vectorized_call @callee(%0, %1) :
      (tensor<...>, tensor<...>) -> tensor<...>
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<Xls_Bits>:$operands);
  let results = (outs Variadic<Xls_Bits>);

  let builders = [
     OpBuilder<(ins "::mlir::func::FuncOp":$callee,
                    CArg<"::mlir::ValueRange", "{}">:$operands), [{
      $_state.addOperands(operands);
      $_state.addAttribute("callee", SymbolRefAttr::get(callee));
      $_state.addTypes(vectorizeTypesAs(callee.getFunctionType().getResults(),
                                        operands.front()));
    }]>,
  ];

  let extraClassDeclaration = [{
    // Get the argument operands to the called function.
    operand_range getArgOperands() {
      return {arg_operand_begin(), arg_operand_end()};
    }
    mlir::MutableOperandRange getArgOperandsMutable() {
      return getOperandsMutable();
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    // Return the callee of this operation.
    mlir::CallInterfaceCallable getCallableForCallee() {
      return getCalleeAttr();
    }
    // Set the callee from the callable.
    void setCalleeFromCallable(mlir::CallInterfaceCallable callee);

    Attribute removeArgAttrsAttr() { return nullptr; }
    Attribute removeResAttrsAttr() { return nullptr; }
    ArrayAttr getArgAttrsAttr() { return nullptr; }
    ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(ArrayAttr) { return; }
    void setResAttrsAttr(ArrayAttr) { return; }
  }];

  let assemblyFormat = [{
    $callee `(` operands `)` attr-dict `:` functional-type(operands, results)
  }];

  let hasCanonicalizeMethod = 1;
}

//===----------------------------------------------------------------------===//
// Verilog operations
//===----------------------------------------------------------------------===//

def Xls_ImportVerilogFileOp : Xls_Op<"import_verilog_file", [
  Symbol,
  SymbolName,
  SymbolVisibility,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Verilog import operation";
  let description = [{
    Represents importing a Verilog file. The symbol name is used to refer to the
    imported module.

    It doesn't define which function to import. It just creates a symbol for the
    referenced file.

    Example:
      xls.import_verilog_file "/path/to/verilog.v" as @x_verilog
  }];
  let arguments = (ins
    StrAttr:$filename,
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility
  );
  let assemblyFormat = [{
    $filename `as` $sym_name prop-dict attr-dict
  }];
  let extraClassDeclaration = [{
    // Imports can always be discarded if they are not used.
    bool canDiscardOnUseEmpty() const { return true; }
  }];
}

#endif

