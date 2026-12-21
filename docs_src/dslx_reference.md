# DSLX Reference

## Overview

DSLX is a domain specific, dataflow-oriented functional language used to build
hardware that can also run effectively as host software. Within the XLS project,
DSLX is also referred to as "the DSL". The DSL targets the XLS compiler (via
conversion to XLS IR) to enable flows for FPGAs and ASICs.

DSLX mimics Rust, while being an immutable expression-based dataflow DSL with
hardware-oriented features; e.g. arbitrary bitwidths, entirely fixed size
objects, fully analyzeable call graph, etc. To avoid arbitrary new
syntax/semantics choices, the DSL mimics Rust where it is reasonably possible;
for example, integer conversions all follow the same semantics as Rust.

Note: There are *some* unnecessary differences today from Rust syntax due to
early experimentation, but they are quickly being removed to converge on Rust
syntax.

Note that other frontends to XLS core functionality will become available in the
future; e.g. [xlscc](https://github.com/google/xls/tree/main/xls/contrib/xlscc), for users
familiar with the C++-and-pragma style of HLS computation. XLS team develops the
DSL as part of the XLS project because we believe it can offer significant
advantages over the C++-with-pragmas approach.

Dataflow DSLs are a good fit for describing hardware, compared to languages
whose design assumes
[von Neumann style computation](https://en.wikipedia.org/wiki/Von_Neumann_architecture)
(global mutable state, sequential mutation by a sequential thread of control).
Using a Domain Specific Language (DSL) provides a more hardware-oriented
representation of a given computation that matches XLS compiler (IR) constructs
closely. The DSL also allows an exploration of HLS without being encumbered by
C++ language or compiler limitations such as non-portable pragmas, magic macros,
or semantically important syntactic conventions. The language is still
experimental and likely to change, but it is already useful for experimentation
and exploration.

This document provides a reference for DSLX, mostly by example. Before perusing
it in detail, we recommend you first read the
[DSLX tutorials](./tutorials/index.md)
to understand the broad strokes of the language.

In this document we use the function to compute a CRC32 checksum to describe
language features. The full code is in
[`examples/dslx_intro/crc32_one_byte.x`](https://github.com/google/xls/tree/main/xls/examples/dslx_intro/crc32_one_byte.x).

## Comments

Just as in languages like Rust/C++, comments start with `//` and last through
the end of the line.

## DSLX Keywords

This is a list of reserved keywords in the DSLX language. Since they are used by
the language, they cannot be used as identifiers in your DSLX code.

<table>
  <tbody>
    <tr>
      <td><code>as</code></td>
      <td><code>bits</code></td>
      <td><code>bool</code></td>
      <td><code>chan</code></td>
      <td><code>const</code></td>
    </tr>
    <tr>
      <td><code>else</code></td>
      <td><code>enum</code></td>
      <td><code>false</code></td>
      <td><code>fn</code></td>
      <td><code>for</code></td>
    </tr>
    <tr>
      <td><code>if</code></td>
      <td><code>impl</code></td>
      <td><code>import</code></td>
      <td><code>in</code></td>
      <td><code>out</code></td>
    </tr>
    <tr>
      <td><code>let</code></td>
      <td><code>match</code></td>
      <td><code>pub</code></td>
      <td><code>proc</code></td>
      <td><code>self</code></td>
    </tr>
    <tr>
      <td><code>Self</code></td>
      <td><code>s1</code>, ..., <code>s64</code></td>
      <td><code>sN</code></td>
      <td><code>spawn</code></td>
      <td><code>struct</code></td>
    </tr>
    <tr>
      <td><code>token</code></td>
      <td><code>true</code></td>
      <td><code>type</code></td>
      <td><code>u1</code>, ..., <code>u64</code></td>
      <td><code>uN</code></td>
    </tr>
    <tr>
      <td><code>unroll_for!</code></td>
      <td><code>use</code></td>
      <td><code>xN</code></td>
    </tr>
  </tbody>
</table>

## Identifiers

All identifiers, e.g., for function names, parameters, and values, follow the
typical naming rules of other languages. The identifiers can start with a
character or an underscore, and can then contain more characters, underscores,
or numbers. They must not be DSLX [keywords](#dslx-keywords). The double
underscore sequence (`__`) is reserved for the toolchain. Examples:

```
a                 // valid
CamelCase         // valid
like_under_scores // valid
_Ok123_321        // valid
_                 // valid

user__name        // reserved for the toolchain
2ab               // not valid
&ade              // not valid
```

However, we suggest the following **DSLX style rules**, which mirror the
[Rust naming conventions](https://doc.rust-lang.org/1.0.0/style/style/naming/README.html).

-   Functions are `written_like_this`

-   User-defined data types are `NamesLikeThis`

-   Constant bindings are `NAMES_LIKE_THIS`

-   `_` is the "black hole" identifier -- a name that you can bind to but should
    never read from, akin to Rust's wildcard pattern match or Python's "unused
    identifier" convention. It should never be referred to in an expression
    except as a "sink".

-   `..` is the "rest of tuple" operator -- a name that you can bind to but
    should never read from, akin to Rust's wildcard pattern match. It should
    never be referred to in an expression except as a "sink".

NOTE Since mutable locals are not supported, there is also
[support for "tick identifiers"](https://github.com/google/xls/issues/212),
where a ' character may appear anywhere after the first character of an
identifier to indicate "prime"; e.g. `let state' = update(state);`. By
convention ticks usually come at the end of an identifier. Since this is not
part of Rust's syntax, it is considered experimental at this time.

### Unused Bindings

If you bind a name and do not use it, a warning will be flagged, and warnings
are errors by default; e.g. this will flag an unused warning:

```dslx-snippet
#[test]
fn my_test() {
    let x = u32:42;  // Not used!
}
```

For cases where it's more readable to *keep* a name, even though it's unused,
you can prefix the name with a leading underscore, like so:

```dslx-snippet
#[test]
fn my_test() {
    let (thing_one, _thing_two) = open_crate();
    assert_eq(thing_one, 1);
}
```

Note that `_thing_two` is unused, but a warning is not flagged because we
indicated via a leading underscore that it was ok for the variable to go unused,
because we felt it enhanced readability.

## Functions

Function definitions begin with the keyword `fn`, followed by the function name,
a parameter list to the function in parenthesis, followed by an `->` and the
return type of the function. After this, curly braces denote the begin and end
of the function body.

The list of parameters can be empty.

A single input file can contain many functions.

Simple examples:

```dslx
fn ret3() -> u32 {
    3  // This function always returns 3.
}

fn add1(x: u32) -> u32 {
    x + 1  // Returns x + 1, but you knew that!
}
```

Functions return the result of their last computed expression as their return
value. There are no explicit return statements. By implication, functions return
exactly one expression; they can't return multiple expressions (but this may
change in the future as we migrate towards some Rust semantics).

Tuples should be returned if a function needs to return multiple values.

### Parameters

Parameters are written as pairs `name` followed by a colon `:` followed by the
`type` of that parameter. Each parameter needs to declare its own type.

Examples:

```
// a simple parameter x of type u32
   x: u32

// t is a tuple with 2 elements.
//   the 1st element is of type u32
//   the 2nd element is a tuple with 3 elements
//       the 1st element is of type u8
//       the 2nd element is another tuple with 1 element of type u16
//       the 3rd element is of type u8
   t: (u32, (u8, (u16,), u8))
```

### Parametric Functions

DSLX functions can be parameterized in terms of the types of its arguments and
in terms of types derived from other parametric values. For instance:

```dslx
fn double(n: u32) -> u32 { n * 2 }

fn self_append<A: u32, B: u32 = {double(A)}>(x: bits[A]) -> bits[B] { x ++ x }

fn main() -> bits[10] { self_append(u5:1) }
```

Parametric bindings cannot be shadowed by another lexical binding in their scope,
including nested blocks. For example, `const A = A % u32:4;` inside a function
parameterized by `A` is rejected; use a distinct name such as `A_MOD` instead.
Ordinary local bindings can still be shadowed, and unrelated functions can use
the same parametric names.

In `self_append(bits[5]:1)`, we see that `A = 5` based off of formal argument
instantiation. Using that value, we can evaluate `B = double(A=5)`. This derived
expression is analogous to C++'s constexpr – a simple expression that can be
evaluated at that point in compilation. Note that the expression must be wrapped
in `{}` curly braces.

See
[advanced understanding](#advanced-understanding-parametricity-constraints-and-unification)
for more information on parametricity.

#### Explicit parametric instantiation

In some cases, parametric values cannot be inferred from function arguments,
such as in the
[`explicit_parametric_simple.x`](https://github.com/google/xls/tree/main/xls/dslx/tests/explicit_parametric_simple.x)
test:

```dslx-snippet
fn add_one<E: u32, F: u32, G: u32 = {E+F}>(lhs: bits[E]) -> bits[G] { ... }
```

For this call to instantiable, both `E` and `F` must be specified. Since `F`
can't be inferred from an argument, we must rely on *explicit parametrics*:

```dslx-snippet
  add_one<1, {2 + 3}>(1);
```

This invocation will bind `1` to `E`, `5` to `F`, and `6` to `G`. Note the curly
braces around the expression-defined parametric: simple literals and constant
references do not need braces (but they *can* have them), but any other
expression requires them.

##### Expression ambiguity

Without curly braces, explicit parametric expressions could be ambiguous;
consider the following, slightly changed from the previous example:

```dslx-snippet
  add_one<1, 2>(3)>(1);
```

Is the statement above computing `add_one<1, (2 > 3)>(1)`, or is it computing
`(add_one<1, 2>(3)) > 1)`? Without additional (and subtle and perhaps
surprising) contextual precedence rules, this would be ambiguous and could lead
to a parse error or, even worse, unexpected behavior.

Fortunately, we can look to Rust for inspiration. Rust's const generics RPF
introduced the `{ }` syntax for disambiguating just this case in generic
specifications. With this, any expressions present in a parametric specification
must be contained within curly braces, as in the original example.

At present, if the braces are omitted, some unpredictable error will occur. Work
to improve this is tracked in
[XLS GitHub issue #321](https://github.com/google/xls/issues/321).

### Function Calls

Function calls are expressions and look and feel just like one would expect from
other languages. For example:

```dslx
fn callee(x: bits[32], y: bits[32]) -> bits[32] { x + y }

fn caller() -> u32 { callee(2, 3) }
```

If more than one value should be returned by a function, a tuple type should be
returned.

### Built-In Functions and Standard Library

The DSL has several built-in functions and standard library modules. For details
on the available functions to invoke, see
[DSLX Built-In Functions and Standard Library](./dslx_std.md).

## Types

### Bit Type

The most fundamental type in DSLX is a variable length bit type denoted as
`bits[n]`, where `n` is a constant. For example:

```
bits[1]   // a single bit
uN[1]     // explicitly noting single bit is unsigned
u1        // convenient shorthand for bits[1]

bits[8]   // an 8-bit datatype, yes, a byte
u8        // convenient shorthand for bits[8]
bits[32]  // a 32-bit datatype
u32       // convenient shorthand for bits[32]
bits[256] // a 256-bit datatype

bits[0]   // possible, but, don't do that
```

DSLX introduces aliases for commonly used types, such as `u8` for an 8-wide bit
type, or `u32` for a 32-bit wide bit type. These are defined up to `u64`.

All `u*`, `uN[*]`, and `bits[*]` types are interpreted as unsigned integers.
Signed integers are specified via `s*` and `sN[*]`. Similarly to unsigned
numbers, the `s*` shorthands are defined up to `s64`. For example:

```
sN[1]
s1

sN[64]
s64

sN[256]

sN[0]
s0
```

Signed numbers differ in their behavior from unsigned numbers primarily via
operations like comparisons, (variable width) multiplications, and divisions.

#### Parametric Signedness

The DSL also has a way to make a function parameterized on the signedness of a
type, via the `xN` type constructor:

```dslx
// Parametric function that gives back a zero bits value of arbitrary
// signedness and size.
fn p<S: bool, N: u32>() -> xN[S][N] { xN[S][N]:0 }

#[test]
fn test_parametric_signedness() {
    assert_eq(p<false, 32>(), u32:0);
    assert_eq(p<true, 32>(), s32:0);
    assert_eq(p<true, 64>(), s64:0);
}
```

The above example shows that `xN[false][32]` is an equivalent type to `u32`, and
`xN[true][64]` is an equivalent type to `s64`.

The name `xN` indicates that it can be either `uN` or `sN` based on the first
"signedness" given to the type constructor, which should be a `bool`. After the
signedness is given, the bit-width for the type is provided, and that gives all
the information to describe an arbitrary-signedness bit type.

#### Bit Type Attributes

Bit types have helpful type-level attributes that provide limit values, similar
to `std::numeric_limits` in C++. For example:

```dslx-snippet
u3::MAX   // u3:0b111 the "fill with ones" value
s3::MAX   // s3:0b011 the "maximum signed" value

u3::ZERO  // u3:0b000 the "fill with zeros" value
s3::ZERO  // s3:0b000 the "fill with zeros" value

u3::MIN   // u3:0b000 the minimum u3 value
s3::MIN   // s3:0b100 AKA s3:-4 the minimum s3 value
```

#### Character Constants

Characters are a special case of bits types: they are implicitly-type as u8.
Characters can be used just as traditional bits:

```dslx
fn add_to_null(x: u8) -> u8 {
    let null: u8 = '\0';
    x + null
}

#[test]
fn test_main() { assert_eq('a', add_to_null('a')) }
```

DSLX character constants support the
[full Rust set of escape sequences](https://doc.rust-lang.org/reference/tokens.html)
with the exception of unicode.

### Enum Types

DSLX supports enumerations as a way of defining a group of related, scoped,
named constants that do not pollute the module namespace. For example:

```dslx
enum Opcode : u3 {
    FIRE_THE_MISSILES = 0,
    BE_TIRED = 1,
    TAKE_A_NAP = 2,
}

fn get_my_favorite_opcode() -> Opcode { Opcode::FIRE_THE_MISSILES }
```

Note the use of the double-colon to reference the enum value. This code
specifies that the enum behaves like a `u3`: its storage and extension (via
casting) behavior are defined to be those of a `u3`. Attempts to define an enum
value outside of the representable `u3` range will produce a compile time error.

```dslx-bad
enum Opcode : u3 {
    FOO = 8  // Causes compile time error!
}
```

Enums can be compared for equality/inequality, but they do not permit arithmetic
operations, they must be cast to numerical types in order to perform arithmetic:

```dslx
enum Opcode : u3 {
    NOP = 0,
    ADD = 1,
    SUB = 2,
    MUL = 3,
}

fn same_opcode(x: Opcode, y: Opcode) -> bool {
    x == y  // ok
}

fn next_in_sequence(x: Opcode, y: Opcode) -> bool {
    // x+1 == y // does not work, arithmetic!
    x as u3 + 1 == (y as u3)  // ok, casted first
}
```

As mentioned above, casting of enum-values works with the same casting/extension
rules that apply to the underlying enum type definition. For example, this cast
will sign extend because the source type for the enum is signed. (See
[numerical conversions](#numerical-conversions) for the full description of
extension/truncation behavior.)

```dslx
enum MySignedEnum : s3 {
    LOW = -1,
    ZERO = 0,
    HIGH = 1,
}

fn extend_to_32b(x: MySignedEnum) -> u32 {
    x as u32  // Sign-extends because the source type is signed.
}

#[test]
fn test_extend_to_32b() { assert_eq(extend_to_32b(MySignedEnum::LOW), 0xffffffff) }
```

Casting *to* an enum is also permitted. However, in most cases errors from
invalid casting can only be found at runtime, e.g., in the DSL interpreter or
flagging a fatal error from hardware. Because of that, it is recommended to
avoid such casts as much as possible.

### Tuple Type

A tuple is a fixed-size ordered set, containing elements of heterogeneous types.
Tuples elements can be any type, e.g. bits, arrays, structs, tuples. Tuples may
be empty (an empty tuple is also known as the unit type), or contain one or more
types.

Examples of tuple values:

```dslx-snippet
// The unit type, carries no information.
let unit = ();

// A tuple containing two bits-typed elements.
let pair = (u3:0b100, u4:0b1101);
```

Example of a tuple type:

```dslx
// The type of a tuple with 2 elements.
//   the 1st element is of type u32
//   the 2nd element is a tuple with 3 elements
//       the 1st element is of type u8
//       the 2nd element is another tuple with 1 element of type u16
//       the 3rd element is of type u8
type MyTuple = (u32, (u8, (u16), u8));
```

To access individual tuple elements use simple indices, starting at 0. For
example, to access the second element of a tuple (index 1):

```dslx
#[test]
fn test_tuple_access() {
    let t = (u32:2, u8:3);
    assert_eq(t.1, 3)
}
```

Such indices can only be numeric literals; parametric symbols are not allowed.

Tuples can be "destructured", similarly to how pattern matching works in `match`
expressions, which provides a convenient syntax to name elements of a tuple for
subsequent use. See `a` and `b` in the following:

```dslx-snippet
#[test]
fn test_tuple_destructure() {
  let t = (u32:2, u8:3);
  let (a, b) = t;
  assert_eq(a, 2);
  assert_eq(b, 3)
}
```

Just as values can be discarded in a `let` by using the "black hole identifier"
`_`, don't-care values can also be discarded when destructuring a tuple:

```dslx-snippet
#[test]
fn test_black_hole() {
  let t = (u32:2, true);
  let (_, v) = t;
  assert_eq(v, true)
}
```

The "black hole identifier" `_`, always matches *exactly one element*.

The "rest of tuple" operator `..` can be used to discard consecutive values when
destructuring a tuple:

```dslx-snippet
#[test]
fn test_rest_of_tuple() {
  let t = (u32:2, u8:3, true);
  let (.., v) = t;
  assert_eq(v, true)
}
```

This operator can be used at the beginning, end, or middle of a tuple
destructuring, though only *once* for a given list of elements in a tuple. It
matches *zero or more* elements.

### Struct Types

Structures are similar to tuples, but provide two additional capabilities: we
name the slots (i.e. struct fields have names while tuple elements only have
positions), and we introduce a new type.

The following syntax is used to define a struct:

```dslx
struct Point { x: u32, y: u32 }
```

Once a struct is defined it can be constructed by naming the fields in any
order:

```dslx
struct Point { x: u32, y: u32 }

#[test]
fn test_struct_equality() {
    let p0 = Point { x: 42, y: 64 };
    let p1 = Point { y: 64, x: 42 };
    assert_eq(p0, p1)
}
```

There is a simple syntax when creating a struct whose field names match the
names of in-scope values:

```dslx
struct Point { x: u32, y: u32 }

#[test]
fn test_struct_equality() {
    let x = u32:42;
    let y = u32:64;
    let p0 = Point { x, y };
    let p1 = Point { y, x };
    assert_eq(p0, p1)
}
```

Struct fields can also be accessed with "dot" syntax:

```dslx
struct Point { x: u32, y: u32 }

fn f(p: Point) -> u32 { p.x + p.y }

fn main() -> u32 { f(Point { x: 42, y: 64 }) }

#[test]
fn test_main() { assert_eq(main(), 106) }
```

Note that structs cannot be mutated "in place", the user must construct new
values by extracting the fields of the original struct mixed together with new
field values, as in the following:

```dslx
struct Point3 { x: u32, y: u32, z: u32 }

fn update_y(p: Point3, new_y: u32) -> Point3 { Point3 { x: p.x, y: new_y, z: p.z } }

fn main() -> Point3 {
    let p = Point3 { x: 42, y: 64, z: 256 };
    update_y(p, 128)
}

#[test]
fn test_main() {
    let want = Point3 { x: 42, y: 128, z: 256 };
    assert_eq(want, main())
}
```

#### Struct Update Syntax

The DSL has syntax for conveniently producing a new value with a subset of
fields updated to reduce verbosity. The "struct update" syntax is:

```dslx
struct Point3 { x: u32, y: u32, z: u32 }

fn update_y(p: Point3) -> Point3 { Point3 { y: 42, ..p } }

fn update_x_and_y(p: Point3) -> Point3 { Point3 { x: 42, y: 42, ..p } }
```

#### Parametric Structs

DSLX also supports parametric structs. For more information on how
type-parametricity works, see the [parametric functions](#parametric-functions)
section.

```dslx
fn double(n: u32) -> u32 { n * 2 }

struct Point<N: u32, M: u32 = {double(N)}> { x: bits[N], y: bits[M] }

fn make_point<A: u32, B: u32>(x: bits[A], y: bits[B]) -> Point<A, B> { Point { x, y } }

#[test]
fn test_struct_construction() {
    let p = make_point(u16:42, u32:42);
    assert_eq(p.x, 42)
}
```

#### Understanding Nominal Typing

As mentioned above, a struct definition introduces a new type. Structs are
nominally typed, as opposed to structurally typed (note that tuples are
structurally typed). This means that structs with different names have different
types, regardless of whether those structs have the same structure (i.e. even
when all the fields of two structures are identical, those structures are a
different type when they have a different name).

```dslx
struct Point { x: u32, y: u32 }

struct Coordinate { x: u32, y: u32 }

fn f(p: Point) -> u32 { p.x + p.y }

#[test]
fn test_ok() { assert_eq(f(Point { x: 42, y: 64 }), 106) }
```

```dslx-bad
#[test]
fn test_type_checker_error() {
    assert_eq(f(Coordinate { x: 42, y: 64 }), 106)
}
```

#### Impl Blocks

An `impl` block attaches constants, type aliases, and functions to a struct.
Inside the block, `Self` refers to the struct type.

```dslx
struct Point { x: u32, y: u32 }

impl Point {
    const NUM_DIMS = u32:2;

    fn zero() -> Self { Point { x: u32:0, y: u32:0 } }

    fn area(self) -> u32 { self.x * self.y }
}

#[test]
fn test_impl() {
    assert_eq(Point::NUM_DIMS, u32:2);
    assert_eq(Point::zero(), Point { x: u32:0, y: u32:0 });
    let p = Point { x: u32:2, y: u32:4 };
    assert_eq(p.area(), u32:8);
}
```

*   Constants and functions without a `self` parameter are accessed through the
    struct name, e.g. `Point::NUM_DIMS` and `Point::zero()`.
*   Functions whose first parameter is `self` (shorthand for `self: Self`) are
    instance methods. They must be called on a value, e.g. `p.area()`;
    `Point::area(p)` is an error.
*   Within the `impl`, its constants can be referenced by their bare name, and
    other methods can be called as `self.method()`.
*   A struct can have at most one `impl` block, and `impl` can only be defined
    for a struct (or a
    [`proc`](#communicating-sequential-processes-aka-procs)).
*   Members of a public struct defined in another module are accessed the same
    way, e.g. `imported::Point::zero()`.

The `impl` for a [parametric struct](#parametric-structs) names the struct's
parametrics, which are then in scope for all of its members. Functions in an
`impl` can also have parametrics of their own.

```dslx
struct Foo<N: u32> {}

impl Foo<N> {
    const N_PLUS_1 = N + u32:1;
}

fn foo<N: u32>() -> u32 { Foo<N>::N_PLUS_1 }

#[test]
fn test_foo32() { assert_eq(foo<u32:32>(), u32:33); }
```

#### Converting Structs to and from Bits

Use `#[derive(ToBits)]` to pack a struct into bits and `#[derive(FromBits)]` to
unpack it. You can derive either trait independently or both together. The bit
width is `bit_count<Self>()`. The first field occupies the most significant
bits. Tuple members and array elements follow the same rule, with element zero
first.

```dslx
#[derive(ToBits, FromBits)]
struct Header { valid: bool, length: u7 }

#[test]
fn test_header() {
    let header = Header { valid: true, length: 5 };
    assert_eq(header.to_bits(), u8:0x85);
    assert_eq(Header::from_bits(u8:0x85), header);
}
```

For a nested struct, the generated code calls its `to_bits()` method or
`from_bits(x)` associated function. These can be derived or handwritten.

Every input to `from_bits` must decode to a valid value. Deriving `FromBits`
therefore requires every enum in the struct, including those in nested structs,
arrays, and tuples, to cover every bit pattern of its underlying type. For
example, an enum with underlying type `u2` must define all four values, even if
the caller only plans to pass three of them. `ToBits` alone has no such
restriction.

#### Default Values

A struct can provide a default value through the builtin `Default` trait, either
by defining `fn default() -> Self` in its `impl` or with `#[derive(Default)]`.
A derived `default` initializes struct-typed fields, including structs nested
inside composite types such as arrays and tuples, with `FieldType::default()`,
and all other fields with zero. Unlike [`zero!<T>`](./dslx_std.md#zerot), this
preserves custom defaults of nested structs:

```dslx
struct Address { base: u32 }

impl Address {
    fn default() -> Self { Address { base: u32:0x1000 } }
}

#[derive(Default)]
struct Config { width: u32, address: Address, history: Address[2] }

#[test]
fn test_default() {
    let config = Config::default();
    assert_eq(config.width, u32:0);
    assert_eq(config.address.base, u32:0x1000);
    assert_eq(config.history[1].base, u32:0x1000);
    assert_eq(zero!<Config>().address.base, u32:0);
}
```

Deriving `Default` fails if a field is, or contains, an enum or a struct without
a `default`.

### Array Type

Arrays can be constructed via bracket notation. All values that make up the
array must have the same type. Arrays can be indexed with indexing notation
(`a[i]`) to retrieve a single element.

```dslx
fn main(a: u32[2], i: u1) -> u32 { a[i] }

#[test]
fn test_main() {
    let x = u32:42;
    let y = u32:64;
    // Make an array with "bracket notation".
    let my_array = [x, y];
    assert_eq(main(my_array, 0), x);
    assert_eq(main(my_array, 1), y);
}
```

Multidimensional array sizes are declared from the innermost dimension to the
outermost dimension (`arr: u32[INNER_DIMENSION][OUTER_DIMENSION]`) and indexed
from the outermost dimension to the innermost dimension
(`arr[OUTER_DIMENSION][INNER_DIMENSION]`).

```dslx
fn make_array() -> u32[3][2] { [[u32:1, 2, 3], [u32:4, 5, 6]] }

#[test]
fn test_make_array() {
    assert_eq(make_array()[0][2], 3);
    assert_eq(make_array()[1][0], 4);
}
```

Note: alternative future syntax for multidimensional array indexing is being
discussed in [google/xls#616](https://github.com/google/xls/issues/616).

Because arrays with repeated trailing elements are common, the DSL supports
ellipsis (`...`) at the end of an array to fill the remainder of the array with
the last noted element. Because the compiler must know how many elements to
fill, in order to use the ellipsis the type must be annotated explicitly as
shown.

```dslx
fn make_array(x: u32) -> u32[3] { [42, x, ...] }

#[test]
fn test_make_array() {
    assert_eq(make_array(42), [42, 42, 42]);
    assert_eq(make_array(64), [42, 64, 64]);
}
```

Note: while arrays with length zero will typecheck, they will otherwise fail to
work in most circumstances (see:
[google/xls#917](https://github.com/google/xls/issues/917)).

Note: in parametric functions that initialize a parametric array `T[N]` where
`N` may be `0`, use
[`zero!<T[N]>()`](./dslx_std.md#zerot)
(e.g., `zero!<u32[N]>()`) instead of `[u32:0, ...]` (since `[u32:0, ...]` has 1
explicit element and fails typechecking when `N = 0`).

<!--
TODO(meheff): Explain arrays and the intricacies of our bits type interpretation
and how it affects arrays of bits etc.
-->

#### Character String Constants

Character strings are a special case of array types, being implicitly-sized
arrays of u8 elements. String constants can be used just as traditional arrays:

```dslx
fn add_one<N: u32>(x: u8[N]) -> u8[N] {
    for (i, result) in u32:0..N {
        update(result, i, result[i] + 1)
    }(x)
}

#[test]
fn test_main() { assert_eq("bcdef", add_one("abcde")) }
```

DSLX string constants support the
[full Rust set of escape sequences](https://doc.rust-lang.org/reference/tokens.html)
\- note that unicode escapes get encoded to their UTF-8 byte sequence. In other
words, the sequence `\u{10CB2F}` will result in an array with hexadecimal values
`F4 8C AC AF`.

Moreover, string can be composed of [characters](#character-constants).

```dslx
fn string_composed_characters() -> u8[10] { ['X', 'L', 'S', ' ', 'r', 'o', 'c', 'k', 's', '!'] }

#[test]
fn test_main() { assert_eq("XLS rocks!", string_composed_characters()) }
```

### Type Aliases

DSLX supports the definition of type aliases.

Type aliases can be used to provide a more human-readable name for an existing
type. The new name is on the left, the existing name on the right:

```dslx
type Weight = u6;
```

We can create an alias for an imported type:

```dslx
// Note: this imports an external file in the codebase.
import xls.dslx.tests.mod_imported;

type MyEnum = mod_imported::MyEnum;

fn main(x: u8) -> MyEnum { x as MyEnum }

#[test]
fn test_main() {
    assert_eq(main(42), MyEnum::FOO);
    assert_eq(main(64), MyEnum::BAR);
}
```

Type aliases can also provide a descriptive name for a tuple type (which is
otherwise anonymous). For example, to define a tuple type that represents a
float number with a sign bit, an 8-bit mantissa, and a 23-bit mantissa, one
would write:

```dslx
type F32 = (u1, u8, u23);
```

After this definition, the `F32` may be used as a type annotation
interchangeably with `(u1, u8, u23)`.

Note, however, that structs are generally preferred for this purpose, as they
are more readable and users do not need to rely on tuple elements having a
stable order in the future (i.e., they are resilient to refactoring).

### Type Casting

Bit types can be cast from one bit-width to another with the `as` keyword. Types
can be widened (increasing bit-width), narrowed (decreasing bit-width) and/or
changed between signed and unsigned. Some examples are found below. See
[Numerical Conversions](#numerical-conversions) for a description of the
semantics.

```dslx
#[test]
fn test_narrow_cast() {
    let twelve = u4:0b1100;
    assert_eq(twelve as u2, 0)
}

#[test]
fn test_widen_cast() {
    let three = u2:0b11;
    assert_eq(three as u4, 3)
}

#[test]
fn test_narrow_signed_cast() {
    let negative_seven = s4:0b1001;
    assert_eq(negative_seven as u2, 1)
}

#[test]
fn test_widen_signed_cast() {
    let negative_one = s2:0b11;
    assert_eq(negative_one as s4, -1)
}

#[test]
fn test_widen_to_unsigned() {
    let negative_one = s2:0b11;
    assert_eq(negative_one as u3, 0b111)
}

#[test]
fn test_widen_to_signed() {
    let three = u2:0b11;
    assert_eq(three as u3, 0b011)
}
```

### Type Checking and Inference

DSLX performs type checking and produces an error if types in an expression
don't match up.

`let` expressions also perform type inference, which is quite convenient. For
example, instead of writing:

```dslx-snippet
let ch: u32 = (e & f) ^ ((!e) & g);
let (h, g, f): (u32, u32, u32) = (g, f, e);
```

one can write the following, as long as the types can be properly inferred:

```dslx-snippet
let ch = (e & f) ^ ((!e) & g);
let (h, g, f) = (g, f, e);
```

Note that type annotations can still be added and be used for program
understanding, as they they will be checked by DSLX.

### Type Inference Details

#### Type Inference Background

All expressions in the language's expression grammar have a deductive type
inference rule. The types must be known for inputs to an
operator/function[^usebeforedef] and every expression has a way to determine its
type from its operand expressions.

DSLX uses deductive type inference to check the types present in the program.
Deductive type inference is a set of (typically straightforward) deduction
rules: Hindley-Milner style deductive type inference determines the result type
of a function with a rule that only observes the input types to that function.
(Note that operators like '+' are just slightly special functions in that they
have predefined special-syntax-rule names.)

#### Bindings and Environment

In DSLX code, the "environment" where names are bound (sometimes also referred
to as a *symbol table*) is called the
[`Bindings`](https://github.com/google/xls/tree/main/xls/dslx/frontend/bindings.h) -- it
maps identifiers to the AST node that defines the name (`{string: AstNode}`),
which can be combined with a mapping from AST node to its deduced type
(`{AstNode: ConcreteType}`) to resolve the type of an identifier in the program.
`Let` is one of the key nodes that populates these `Bindings`, but anything that
creates a bound name does as well (e.g. parameters, for loop induction
variables, etc.).

#### Operator Example

For example, consider the binary (meaning takes two operands) / infix (meaning
it syntactically is placed between its operands) '+' operator. The simple
deductive type inference rule for '+' is:

`(T, T) -> T`

This means that the left hand side operand to the '+' operator is of some type
(call it `T`), the right hand side operand to the '+' operator must be of that
same type, `T`, and the result of that operator is then (deduced) to be of the
same type as its operands, `T`.

Let's instantiate this rule in a function:

```dslx
fn add_wrapper(x: bits[2], y: bits[2]) -> bits[2] { x + y }
```

This function wraps the '+' operator. It presents two arguments to the '+'
operator and then checks that the annotated return type on `add_wrapper` matches
the deduced type for the body of that function; that is, we ask the following
question of the '+' operator (since the type of the operands must be known at
the point the add is performed):

`(bits[2], bits[2]) -> ?`

To resolve the `?` the following procedure is being used:

-   Pattern match the rule given above `(T, T) -> T` to determine the type `T`:
    the left hand side operand is `bits[2]`, called `T`.
-   Check that the right hand side operand is also that same `T`, which it is:
    another `bits[2]`.
-   Deduce that the result type is that same type `T`: `bits[2]`.
-   That becomes the return type of the body of the function. Check that it is
    the same type as the annotated return type for the function, and it is!

The function is annotated to return `bits[2]`, and the deduced type of the body
is also `bits[2]`. Qed.

#### Type errors

A **type error** would occur in the following:

```dslx-bad
fn add_wrapper(x: bits[2], y: bits[3]) -> bits[2] { x + y }
```

Applying the type deduction rule for '+' finds an inconsistency. The left hand
side operand has type `bits[2]`, called `T`, but the right hand side is
`bits[3]`, which is not the same as `T`. Because the deductive type inference
rule does not say what to do when the operand types are different, it results in
a type error which is flagged at this point in the program.

#### Let Bindings, Names, and the Environment

In the DSL, `let` is an expression. It may not seem obvious at a glance, but it
is! As a primer see the [type inference background](#type-inference-background)
and how [names are resolved in an environment](#bindings-and-environment).

`let` expressions are of the (Rust-inspired) form:

`let $name: $annotated_type = $expr; $subexpr`

`$name` gets "bound" to a value of type `$annotated_type`. The `let` typecheck
rule must **both** check that `$expr` is of type `$annotated_type`, as well as
determine the type of `$subexpr`, which is the type of the overall "let
expression".

In this example, the result of the `let` expression is the return value --
`$subexpr` (`x + x`) can use the `$name` (`x`) which was "bound":

```dslx
fn main(y: u32) -> u64 {
    let x = y as u64;
    x + x
}
```

If we invoke `main(2)` we will the evaluate `let` expression -- it creates a
binding of `x` to the value `u64:2`, and then evaluates the expression `x + x`
in that environment, so the result of the `let` expression's `$subexpr` is
`u64:4`.

## Statements

### Imports

DSLX modules can import other modules via the `import` keyword. Circular imports
are not permitted (the dependencies among DSLX modules must form a DAG, as in
languages like Go).

The import statement takes the following form:

```dslx
import std;
```

The standard library modules (such as `std`) live in a special location known
the DSL as built-in paths to look for modules -- imports of "normal"
(user-written) modules take full paths relative to the root of execution and
DSLX path.

```dslx-snippet
import path.to.my.imported_module;
```

With that statement, the module will be accessible as (the trailing identifier
after the last dot) `imported_module`; e.g. the program can refer to
`imported_module::IMPORTED_MODULE_PUBLIC_CONSTANT`.

NOTE Imports are relative to the Bazel "depot root" -- for external use of the
tools, a `DSLX_PATH` will be exposed, akin to a `PYTHONPATH`, for users to
indicate paths where were should attempt module discovery.

NOTE Importing **does not** introduce any names into the current file other than
the one referred to by the import statement. That is, if `imported_module` had a
constant `FOO` defined in it, this is referred to via `imported_module::FOO`;
`FOO` does not "magically" get put in the current scope. This is analogous to
how wildcard imports are discouraged in other languages (e.g. `from import *` in
Python) on account of leading to "namespace pollution" and needing to specify
what happens when names conflict.

If you want to change the name of the imported module (for reference inside of
the importing file) you can use the `as` keyword:

```dslx-snippet
import path.to.my.imported_module as im;
```

Just using the above construct,
`imported_module::IMPORTED_MODULE_PUBLIC_CONSTANT` is *not* valid, only
`im::IMPORTED_MODULE_PUBLIC_CONSTANT`. However, both statements can be used on
different lines:

```dslx-snippet
import path.to.my.imported_module;
import path.to.my.imported_module as im;
```

In this case, either `im::IMPORTED_MODULE_PUBLIC_CONSTANT` or
`imported_module::IMPORTED_MODULE_PUBLIC_CONSTANT` can be used to refer to the
same thing.

Here is an example using the same function via two different aliases for the
same module:

```dslx
// Note: this imports an external file in the codebase under two different
// names.
import xls.dslx.tests.mod_imported;
import xls.dslx.tests.mod_imported as mi;

fn main(x: u3) -> u1 { mod_imported::my_lsb(x) || mi::my_lsb(x) }

#[test]
fn test_main() { assert_eq(main(0b001), 0b1) }
```

### Public module members

Module members are private by default and not accessible from any importing
module. To make a member public/visible to importing modules, the `pub` keyword
must be added as a prefix; e.g.

```dslx
const FOO = u32:42;  // Not accessible to importing modules.
pub const BAR = u32:64;  // Accessible to importing modules.
```

This applies to other things defined at module scope as well: functions, enums,
type aliases, etc.

```dslx
import xls.dslx.tests.mod_imported;
import xls.dslx.tests.mod_imported as mi;

fn main(x: u3) -> u1 {
    // Use function via both module names.
    mod_imported::my_lsb(x) || mi::my_lsb(x)
}

#[test]
fn test_main() { assert_eq(main(0b001), 0b1) }
```

### Module attributes

A limited number of attributes may be applied at module scope, using the
following syntax, which is conventionally placed at the top of the module (`.x`
file):

```dslx-snippet
#![allow(nonstandard_constant_naming)]

// .. rest of the module ..
```

-   `#![allow(nonstandard_constant_naming)]` disables the warning that is
    usually produced for non-standard constant names -- typically DSLX warns if
    they are not `SCREAMING_SNAKE_CASE` as per the Rust style guide. (This is
    useful for things like automatically generated files where perhaps we'd
    prefer not to rewrite names vs. leaving them in some other, nonstandard,
    identifier form.)

### Const

The `const` keyword is used to define module-level constant values. Named
constants are usable anywhere a literal value can be used:

```dslx
const FOO = u8:42;

fn match_const(x: u8) -> u8 {
    match x {
        FOO => 0,
        _ => 42,
    }
}

#[test]
fn test_match_const_not_binding() {
    assert_eq(match_const(0), 42);
    assert_eq(match_const(1), 42);
    assert_eq(match_const(42), 0);
}

fn h(t: (u8, (u16, u32))) -> u32 {
    match t {
        (FOO, (x, y)) => (x as u32) + y,
        (_, (y, 42)) => y as u32,
        _ => 7,
    }
}

#[test]
fn test_match_nested() {
    assert_eq(h((42, (1, 2))), 3);
    assert_eq(h((0, (1, 42))), 1);
    assert_eq(h((0, (1, 0))), 7);
}
```

## Expressions

### Literals

DSLX supports construction of literals using the syntax `Type:Value`. For
example `u16:1` is a 16-wide bit array with its least significant bit set to
one. Similarly `s8:12` is an 8-wide bit array with its least significant four
bits set to `1100`.

DSLX supports initializing using binary, hex or decimal syntax:

```dslx
#[test]
fn test_literal_initialization() {
    assert_eq(u8:12, 0b00001100);
    assert_eq(u8:12, 0x0c);
}
```

When constructing literals, DSLX will trigger an error if the constant will not
fit in a bit array of the annotated size. So for example, trying to construct
the literal `u8:256` will trigger an error of the form:

`TypeInferenceError: uN[8] Value '256' does not fit in the bitwidth of a uN[8]
(8). Valid values are [0, 255].`

This also applies to signed values, such as `s8:128`; this would also trigger an
error of the form:

`TypeInferenceError: sN[8] Value '128' does not fit in the bitwidth of a sN[8]
(8). Valid values are [-128, 127].`

### Grouping Expression

As in mathematical notation and many programming languages, an expression can be
surrounded with an opening and closing parenthesis to make it the highest
precedence (or simply for readability). For example, this expression evaluates
to `u32:9`: `(u32:1 + 2) * 3`.

### Unary Expressions

DSLX supports two types of unary expressions with type signature `(xN[N]) ->
xN[N]`:

-   bit-wise not (the `!` operator)
-   negate (the `-` operator, which computes two's complement negation)

### Binary Expressions

DSLX supports a familiar set of binary expressions. There are two categories of
binary expressions. A category where both operands to the expression must be of
the same bit type (i.e., not arrays or tuples), and a category where the
operands can be of arbitrary bit types (i.e., shift expressions).

#### Expressions with operands of the same type.

The following expressions have type signature `(xN[N], xN[N]) -> xN[N]`.

-   bit-wise or (`|`)
-   bit-wise and (`&`)
-   bit-wise xor (`^`)
-   add (`+`)
-   subtract (`-`)
-   multiply (`*`)

Functions like
[`std::smul`](https://github.com/search?q=repo%3Agoogle%2Fxls+path%3Axls%2Fdslx/stdlib/std.x%20%22fn+smul%22)
are convenient helpers when you are working with mixed widths. Because these
expressions return the same type as the operands, if you want a carry you need
to widen the inputs (e.g.,
[`std::uadd_with_overflow`](https://github.com/search?q=repo%3Agoogle%2Fxls+path%3Axls%2Fdslx/stdlib/std.x%20%22fn+uadd_with_overflow%22)
). The optimizer will narrow the operands and produce efficient hardware,
especially with trivial zero-/sign-extended operands like `std::smul` and
`std::uadd_with_overflow`.

#### Logical Expressions

-   logical or (`||`)
-   logical and (`&&`)

These are binary operations that are of the type `(bool, bool) -> bool`. (Note
that `bool` is equivalent to `u1`.)

#### Shift Expressions

Shift expressions include:

-   shift-right logical (`>>`)
-   shift-left (`<<`)

These are binary operations that don't require the same type on the left and
right hand side. The right hand side must be unsigned, but it does not need to
be the same type or width as the left hand side, so the type signature for these
operations is: `(xN[M], uN[N]) -> xN[M]`. If the right hand side is a literal
value it does not need to be type annotated. For example:

```dslx
fn shr_two(x: s32) -> s32 { x >> 2 }
```

Note that, as in Rust, the semantics of the shift-right (`>>`) operation depends
on the signedness of the left hand side. For a signed-type left hand side, the
shift-right (`>>`) operation performs a shift-right arithmetic and, for a
unsigned-type left hand side, the shift-right (`>>`) operation performs a
shift-right (logical).

### Comparison Expressions

Comparison expressions require operands of the same type and return `bool`
(`bits[1]`). Equality operators (`==`, `!=`) and the `assert_eq` and `assert_ne`
builtins support bits and enums. They also support arrays, tuples, and ordinary
structs when the element type or every member type supports equality,
recursively.

Ordering operators (`<`, `<=`, `>`, `>=`) require bits-typed operands. To
order numeric enum values, cast both operands to the enum's underlying integer
type.

-   equal (`==`)
-   not-equal (`!=`)
-   greater-equal (`>=`)
-   greater (`>`)
-   less-equal (`<=`)
-   less (`<`)

### Concat Expression

Bitwise concatenation is performed with the `++` operator. The value on the left
hand side becomes the most significant bits, and the value on the right hand
side becomes the least significant bits. Both of the operands must be unsigned.
(See [numerical conversions](#numerical-conversions) for details on converting
signed numbers to unsigned.)

Concatenation operations may be chained together as shown:

```dslx
#[test]
fn test_bits_concat() {
    assert_eq(u2:0b11 ++ u6:0b000000, u8:0b11000000);
    assert_eq(u2:0b00 ++ u6:0b000111, u8:0b00000111);
    assert_eq(u1:1 ++ u2:0b00 ++ u3:0b111, u6:0b100111);
    assert_eq(u1:0 ++ u2:0b01 ++ u3:0b000, u6:0b001000);
    assert_eq(u16:0xdead ++ u16:0xbeef, u32:0xdeadbeef);
}
```

### Block Expressions

Block expressions enable subordinate scopes to be defined, e.g.,:

```dslx-snippet
let a = {
    let b = u32:1;
    b + 3
};
```

Above, `a` is equal to `4`.

The value of a block expression is that of its last contained expression, or
`()` if a final expression is omitted:

```dslx-snippet
let a = { let b = u32:1; };
```

In the above case, `a` is equal to `()`.

Since DSLX does not currently have the concept of lifetimes, and since names can
be rebound (i.e., this is valid: `let a = u32:0; let a = u32:1;`), blocks have
the following uses:

-   to syntactically form the body of functions and loops
-   to limit the scope of variables
-   to increase readability

### `match` Expression

`match` expressions permit "pattern matching" on data, like a souped-up "switch"
statement. It can both test for values (like a conditional guard) and bind
values to identifiers for subsequent use. For example:

```dslx
fn f(t: (u8, u32)) -> u32 {
    match t {
        (42, y) => y,
        (_, y) => y + 77,
    }
}
```

If the first member of the tuple is the value is `42`, we pass the second tuple
member back as-is from the function. Otherwise, we add `77` to the value and
return that. The `_` symbolizes "I don't care about this value".

Just like literal constants, pattern matching can also match via named
constants. For example, consider this variation on the above:

```dslx
const MY_FAVORITE_NUMBER = u8:42;

fn f(t: (u8, u32)) -> u32 {
    match t {
        (MY_FAVORITE_NUMBER, y) => y,
        (_, y) => y + 77,
    }
}
```

This also works with nested tuples; for example:

```dslx
const MY_FAVORITE_NUMBER = u8:42;

fn f(t: (u8, (u16, u32))) -> u32 {
    match t {
        (MY_FAVORITE_NUMBER, (y, z)) => y as u32 + z,
        (_, (y, 42)) => y as u32,
        _ => 7,
    }
}
```

Here we use a "catch all" wildcard pattern in the last `match` arm to ensure the
`match` expression always matches the input somehow.

!!! WARNING
    This "catch all" (i.e. an
    [irrefutable pattern](https://doc.rust-lang.org/book/ch18-02-refutability.html))
    is [currently required](https://github.com/google/xls/issues/204) in **all**
    `match` expressions, even if the other `match` arms form an exhaustive set of
    refutable patterns (e.g., matching against fully specified enumerators).

We can also `match` on ranges of values using the "range" syntax:

```dslx
fn f(x: u32) -> u32 {
    match x {
        1..3 => 0,
        4..=5 => 1,
        _ => x,
    }
}

#[test]
fn test_f() {
    // Note: the limit of the range syntax a..b is exclusive.
    assert_eq(f(1), 0);
    assert_eq(f(2), 0);
    assert_eq(f(3), 3);
    // Note: the limit of the range syntax a..=b is inclusive.
    assert_eq(f(4), 1);
    assert_eq(f(5), 1);
    assert_eq(f(6), 6);
}
```

Or on multiple patterns per arm using the `|` operator:

```dslx
fn f(x: u32) -> u32 {
    match x {
        1 | 3 => 0,
        _ => x,
    }
}

#[test]
fn test_f() {
    assert_eq(f(1), 0);
    assert_eq(f(2), 2);
    assert_eq(f(3), 0);
}
```

#### Redundant Patterns

`match` will flag an error if a *syntactically identical* pattern is typed
twice; e.g.,

```dslx-bad
const FOO = u32:42;
fn f(x: u32) -> u2 {
    match x {
        FOO => 0,
        FOO => 1,  // Identical pattern!
        _ => 2,
    }
}
```

Only the first pattern will ever match, so it is fully redundant (and therefore
likely a user error they'd like to be informed of). Note that *equivalent* but
not *syntactically identical* patterns will not be flagged in this way.

```dslx
const FOO = u32:42;
const BAR = u32:42;  // Compares `==` to `FOO`.

fn f(x: u32) -> u2 {
    match x {
        FOO => 0,
        BAR => 1,  // _Equivalent_ pattern, but not syntactically identical.
        _ => 2,
    }
}
```

### `let` Expression

`let` expressions work the same way as let expressions in other functional
languages (such as the ML family languages). `let` expressions provide a nested,
lexically-scoped, list of binding definitions. The scope of the binding is the
expression on the right hand side of the declaration. For example:

```dslx-snippet
let a: u32 = 1 + 2;
let b: u32 = a + 3;
b
```

would bind (and return as a value) the value `6` which corresponds to `b` when
evaluated. In effect there is little difference to other languages like C/C++ or
Python, where the same result would be achieved with code similar to this:

```python
a = 1 + 2
b = a + 3
return b
```

However, `let` expressions are lexically scoped. In above example, the value `3`
is bound to `a` only during the combined `let` expression sequence. There is no
other type of scoping in DSLX.

### `if` Expression

DSLX offers an `if` expression, which is very similar to the Rust `if`
expression:

```
if condition { consequent } else { alternate }
```

This corresponds to the C/C++ ternary `?:` operator:

```
condition ? consequent : alternate
```

In DSLX, the `else` branch is optional. If it is not provided, it is treated as
though there is an `else` branch that returns the unit type `()`:

```
if condition { consequent }
// is equivalent to:
if condition { consequent } else { () }
```

This implies that if the `else` branch is omitted, the `consequent` must also
return the unit type `()` to ensure the whole if expression produces a
consistent result.

!!! NOTE
    Unlike a C++ `if` statement or a ternary operator `?:`, DSLX `if` is an
    *expression* that must always produce a result value, not just a *statement*
    that causes a mutating effect.

Furthermore, you can have multiple branches via `else if`:

```
if condition0 { consequent0 } else if condition1 { consequent1 } else { alternate }
```

which corresponds to the C/C++:

```
condition0 ? consequent0 : (condition1 ? consequent1 : alternate)
```

Note: a `match` expression can often be a better choice than having a long
`if/else if/.../else` chain.

For example, in the FP adder module (modules/fp32_add_2.x), there is code like
the following:

```
[...]
let result_fraction = if wide_exponent < 255 { result_fraction } else { 0 };
let result_exponent = if wide_exponent < 255 { wide_exponent as u8 } else { 255 };
```

### Iterable Expression

Iterable expressions are used in counted `for` loops. DSLX currently supports
two types of iterable expressions: range and `enumerate`.

The range expression `m..n` represents a range of values from `m` to `n-1`. This
example will run from 0 to 4 (exclusive):

```
for (i, accum) in u32:0..4 {
  ...
}
```

The range expression `m..=n` represents a range of values from `m` to `n`,
inclusive.

A range expression is evaluated at compile time as a constant array containing
the values in the range.

`enumerate` iterates over the elements of an array type and produces pairs of
`(index, value)`, similar to enumeration constructs in languages like Python or
Go.

In the example below, the loop will iterate 8 times, following the array
dimension of `x`. Each iteration produces a tuple with the current index `i`
ranging from 0 to 7 and the value at the index `e = x[i]`.

```
fn prefix_scan_eq(x: u32[8]) -> u3[8] {
  let (_, _, result) =
    for ((i, e), (prior, count, result)) in std::enumerate(x) {...
```

### `for` Expression

DSLX currently supports synthesis of "counted" `for` loops (loops that have a
clear upper bound on their number of iterations). These loops are capable of
being generated as unrolled pipeline stages: when generating a pipeline, the XLS
compiler will unroll and specialize the iterations.

NOTE In the future, support `for` loops with an unbounded number of iterations
may be permitted, but will only be possible to synthesize as a time-multiplexed
implementation, since pipelines cannot be unrolled indefinitely.

#### Syntax

```
for (index, accumulator) [: (type-of-index, type-of-accumulator)] in iterable {
   body-expression
} (initial-accumulator-value)
```

The type annotations in the above example is optional, but often helpful to be
included for increased clarity.

Because DSLX is a pure dataflow description, a `for` loop is an expression that
produces a value. As a result, you can use the output of a `for` loop just like
any other expression:

```dslx-snippet
let final_accum = for (i, accum) in u32:0..8 {
  let new_accum = f(accum);
  new_accum
}(init_accum);
```

Conceptually the `for` loop "evolves" the accumulator as it iterates, and
ultimately evaluates to the last value of that accumulator.

#### Examples

Add up all values from 0 to 4 (exclusive). Note that we pass the accumulator's
initial value in as a parameter to this expression.

```dslx-snippet
for (i, accum) in u32:0..4 {
  accum + i
}(u32:0)
```

To add up values from 7 to 11 (exclusive), one would write:

```dslx-snippet
let base = u32:7;
for (i, accum) in u32:0..4 {
  accum + base + i
}(u32:0)
```

"Loop invariant" values (values that do not change as the loop runs) can be used
in the loop body, for example, note the use of `outer_thing` below:

```dslx-snippet
let outer_thing = u32:42;
for (i, accum) in u32:0..4 {
    accum + i + outer_thing
}(u32:0)
```

Both the index and accumulator can be of any valid type, in particular, the
accumulator can be a tuple type, which is useful for evolving a group of values.
For example, this `for` loop "evolves" two arrays:

```dslx-snippet
for (i, (xs, ys)): (u32, (u16[3], u8[3])) in u32:0..4 {
  ...
}((init_xs, init_ys))
```

Note in the above example arrays are dataflow values just like anything else. To
conditionally update an array every other iteration:

```dslx-snippet
let result = for (i, array) in u32:0..8 {
  // Update every other cell with the square of the index.
  if i % 2 == 0 { update(array, i, i*i) } else { array }
}(u4[8]:[0, ...]);
```

### `unroll_for!` Expression

`unroll_for!` has the same syntax as a `for` expression, but the loop is
unrolled while the module is type checked: the body is copied once per element
of the iterable, and each copy sees its index as a compile-time constant. The
form `const for` is an equivalent spelling.

```dslx-snippet
unroll_for! (index, accumulator) [: (type-of-index, type-of-accumulator)] in iterable {
   body-expression
} (initial-accumulator-value)
```

Because the loop is unrolled at type-checking time:

*   The iterable must be a compile-time constant, such as `u32:0..u32:4`, a
    range bounded by a parametric (`u32:0..N`), or a constant array. A bound
    that is only known at runtime, such as a function parameter, is a type
    error (`... is not constexpr`).
*   In each unrolled copy the index is a constant, so the body can use it where
    a constant is required, for example to index an array of channels or to
    size a type. If the initial accumulator and the body are constant too, the
    result of the whole loop is a constant and can be bound with `const`.

As with `for`, the pattern must be a two-element `(index, accumulator)` tuple,
and the loop evaluates to the final accumulator value:

```dslx-snippet
let sum = unroll_for! (i, acc): (u32, u32) in u32:0..u32:4 {
  acc + i
}(u32:0);  // sum == u32:6
```

When the loop is only needed for its side effects, use `()` as the
accumulator. For example, a proc can receive from every channel of a channel
array:

```dslx-snippet
unroll_for! (i, ()): (u32, ()) in u32:0..u32:4 {
  let (_, v) = recv(token(), inputs[i]);
  trace_fmt!("input {}: {}", i, v);
}(());
```

Loops can be nested. Since the outer index is a constant, an inner loop may
even use it as a bound (`u32:0..row`). A common use is spawning a grid of procs:

```dslx-snippet
unroll_for! (row, ()): (u32, ()) in u32:0..ROWS {
  unroll_for! (col, ()): (u32, ()) in u32:0..COLS {
    Node::new(input_consumers[row][col], output_producers[row][col]).spawn();
  }(());
}(());
```

See [channel arrays and loop-based spawning](./tutorials/how_to_use_procs.md#channel-arrays-and-loop-based-spawning)
for a complete example.

### Lambda Expressions

DSLX provides support for lambda expressions, which are most useful within `map`
as a way to iterate over an array without using a `for` loop.

#### Syntax

```
| index [: type-of-index] | [ -> return-type] { body-expression }
```

#### Examples

Square each element between 0 and 9, inclusive.

```dslx-snippet
map(0..10, |i| { i * i })
```

Create an array where every even number is replaced with 0.

```dslx-snippet
map(0..10, |i| { if i % 2 == 0 { 0 } else { i }})
```

Create a 2D array where each element is the sum of the indices.

```dslx-snippet
map(u32:0..5, |i: u32| -> u32[5] { map(u32:0..5, |j: u32| -> u32 { i + j }) })
```

### Numerical Conversions

DSLX adopts the
[Rust rules](https://doc.rust-lang.org/1.30.0/book/first-edition/casting-between-types.html)
for semantics of numeric casts:

-   Casting from **larger bit-widths to smaller bit-widths** will truncate (to
    the LSbs).
    -   This means that **truncating signed values does not preserve the
        previous value of the sign bit**.
-   Casting from a smaller bit-width to a larger bit-width will zero-extend if
    the source is unsigned, or sign-extend if the source is signed.
-   Casting from a bit-width to its own bit-width, between signed/unsigned, is a
    no-op.

```dslx
#[test]
fn test_numerical_conversions() {
    let s8_m2 = s8:-2;
    let u8_m2 = u8:0xfe;

    // Sign extension (source type is signed, and we widen it).
    assert_eq(s8_m2 as s32, -2);
    assert_eq(s8_m2 as u32, 0xfffffffe);
    assert_eq(s8_m2 as s16, -2);
    assert_eq(s8_m2 as u16, 0xfffe);

    // Zero extension (source type is unsigned, and we widen it).
    assert_eq(u8_m2 as u32, 0xfe);
    assert_eq(u8_m2 as s32, 0xfe);

    // Nop (bitwidth is unchanged).
    assert_eq(s8_m2 as s8, -2);
    assert_eq(s8_m2 as u8, 0xfe);
    assert_eq(u8_m2 as u8, 0xfe);
    assert_eq(u8_m2 as s8, -2);
}
```

### Array Conversions

Casting to an array takes bits from the MSb to the LSb; that is, the group of
bits including the MSb ends up as element 0, the next group ends up as element
1, and so on.

Casting from an array to bits performs the inverse operation: element 0 becomes
the MSbs of the resulting value.

All casts between arrays and bits must have the same total bit count.

```dslx
fn cast_to_array(x: u6) -> u2[3] { x as u2[3] }

fn cast_from_array(a: u2[3]) -> u6 { a as u6 }

fn concat_arrays(a: u2[3], b: u2[3]) -> u2[6] { a ++ b }

#[test]
fn test_cast_to_array() {
    let a_value = u6:0b011011;
    let a = cast_to_array(a_value);
    let a_array = [u2:1, 2, 3];
    assert_eq(a, a_array);
    // Note: converting back from array to bits gives the original value.
    assert_eq(a_value, cast_from_array(a));

    let b_value = u6:0b111001;
    let b_array = [u2:3, 2, 1];
    let b = cast_to_array(b_value);
    assert_eq(b, b_array);
    assert_eq(b_value, cast_from_array(b));

    // Concatenation of bits is analogous to concatenation of their converted
    // arrays. That is:
    //
    //  convert(concat(a, b)) == concat(convert(a), convert(b))
    let concat_value = a_value ++ b_value;
    let concat_array = concat_value as u2[6];
    assert_eq(concat_array, concat_arrays(a_array, b_array));

    // Show a few classic "endianness" example using 8-bit array values.
    let x = u32:0xdeadbeef;
    assert_eq(x as u8[4], [u8:0xde, 0xad, 0xbe, 0xef]);
    let y = u16:0xbeef;
    assert_eq(y as u8[2], [u8:0xbe, 0xef]);
}
```

### Bit Slice Expressions

DSLX supports Python-style bit slicing over *unsigned* bits types. Note that
bits are numbered 0..N starting from the right (as you would write it on paper);
the least significant bit, AKA LSb, is rightmost. See for example, the value
`u7:0b100_0111`, which is written as:

```
    Bit    6 5 4 3 2 1 0
  Value    1 0 0 0 1 1 1
```

A slice expression `[N:M]` means to take from bit `N` (inclusive) to bit `M`
exclusive. The start and limit in the slice expression must be signed integral
values.

Aside: This can be confusing, because the `N` stands to the left of `M` in the
expression, but bit `N` would be to the 'right' of `M` in the classical bit
numbering. Additionally, this is not the case in the classical array
visualization, where element 0 is usually drawn on the left.

For example, the expression `[0:2]` would yield:

```
    Bit    6 5 4 3 2 1 0
  Value    1 0 0 0 1 1 1
                     ^ ^  included
                   ^      excluded

  Result:  0b11
```

Note that, as of now, the indices for the `[N:M]` form must be literal numbers
(so the compiler can determine the width of the result). To perform a slice with
a non-literal-number start position, use the `+:` form described below.

The slicing operations also support Python-style slices with offsets from the
start or end. To visualize, one can think of `x[ : -1]` as the equivalent of
`x[from the start : bitwidth - 1]`. Correspondingly, `x[-1 : ]` can be
visualized as `x[ bitwidth - 1 : to the end]`.

For example, to get all bits, *except* the MSb (from the beginning, until the
top element minus 1):

```dslx-snippet
x[:-1]
```

Or to get the two most significant bits:

```dslx-snippet
x[-2:]
```

This results in the nice property that the original complete value can be sliced
into complementary slices such as `[:-2]` (all but the two most significant
bits) and `[-2:]` (the two most significant bits):

```dslx
#[test]
fn slice_into_two_pieces() {
    let x = u5:0b11000;
    let (lo, hi): (u3, u2) = (x[:-2], x[-2:]);
    assert_eq(hi, u2:0b11);
    assert_eq(lo, u3:0b000);
}
```

#### Width Slice

There is also a "width slice" form `x[start +: bits[N]]` - starting from a
specified bit, slice out the next `N` bits. This is equivalent to:
`bits[N]:(x >> start)`. The type can be specified as either signed or unsigned;
e.g. `[start +: s8]` will produce an 8-bit signed value starting at `start`,
whereas `[start +: u4]` will produce a 4-bit unsigned number starting at
`start`. It is considered an error if the slice is out of the bound of the bits.

[Here are many more examples](https://github.com/google/xls/tree/main/xls/dslx/tests/bit_slice_syntax.x):

#### Bit Slice Examples

```dslx
// Identity function helper.
fn id<N: u32>(x: bits[N]) -> bits[N] { x }

#[test]
fn test_bit_slice_syntax() {
    let x = u6:0b100111;
    // Slice out two bits.
    assert_eq(x[0:2], u2:0b11);
    assert_eq(x[1:3], u2:0b11);
    assert_eq(x[2:4], u2:0b01);
    assert_eq(x[3:5], u2:0b00);

    // Slice out three bits.
    assert_eq(x[0:3], u3:0b111);
    assert_eq(x[1:4], u3:0b011);
    assert_eq(x[2:5], u3:0b001);
    assert_eq(x[3:6], u3:0b100);

    // Slice out from the end.
    assert_eq(x[-1:], u1:0b1);
    assert_eq(x[-1:6], u1:0b1);
    assert_eq(x[-2:], u2:0b10);
    assert_eq(x[-2:6], u2:0b10);
    assert_eq(x[-3:], u3:0b100);
    assert_eq(x[-3:6], u3:0b100);
    assert_eq(x[-4:], u4:0b1001);
    assert_eq(x[-4:6], u4:0b1001);

    // Slice both relative to the end (MSb).
    assert_eq(x[-4:-2], u2:0b01);
    assert_eq(x[-6:-4], u2:0b11);

    // Slice out from the beginning (LSb).
    assert_eq(x[:-1], u5:0b00111);
    assert_eq(x[:-2], u4:0b0111);
    assert_eq(x[:-3], u3:0b111);
    assert_eq(x[:-4], u2:0b11);
    assert_eq(x[:-5], u1:0b1);

    // Slicing past the end just means we hit the end (as in Python).
    assert_eq(x[5:7], u1:0b1);
    assert_eq(x[-7:1], u1:0b1);
    assert_eq(x[-7:-6], bits[0]:0);
    assert_eq(x[-6:-6], bits[0]:0);
    assert_eq(x[6:6], bits[0]:0);
    assert_eq(x[6:7], bits[0]:0);
    assert_eq(x[-6:-5], u1:1);

    // Slice of a slice.
    assert_eq(x[:4][1:3], u2:0b11);

    // Slice of an invocation.
    assert_eq(id(x)[2:4], u2:0b01);

    // Explicit-width slices.
    assert_eq(x[2+:u2], u2:0b01);
    assert_eq(x[3+:s3], s3:0b100);
}
```

### Advanced Understanding: Parametricity, Constraints, and Unification

An infamous wrinkle is introduced for parametric functions: consider the
following function:

```dslx-snippet
// (Note: DSLX does not fully support the `T: type` construct shown here yet,
// it is for example purposes only.)
fn add_wrapper<T: type, U: type>(x: T, y: U) -> T {
  x + y
}
```

Based on the inference rule, we know that `+` can only type check when the
operand types are the same. This means we can conclude that type `T` is the same
as type `U`. Once we determine this, we need to make sure anywhere `U` is used
it is consistent with the fact it is the same as `T`. In a sense the `+`
operator is "adding a constraint" that `T` is equivalent to `U`, and trying to
check that fact is valid is under the purview of type inference. The fact that
the constraint is added that `T` and `U` are the same type is referred to as
"unification", as what was previously two entities with potentially different
constraints now has a single set of constraints that comes from the union of its
operand types.

DSLX's typechecker will go through the body of parametric functions per
invocation. As such, the typechecker will always have the invocation's
parametric values for use in asserting type consistency against "constraints"
such as derived parametric expressions, body vs. annotated return type equality,
and expression inference rules.

### Operator Precedence

DSLX's operator precedence matches Rust's. Listed below are DSLX's operators in
descending precedence order. Binary operators at the same level share the same
associativity and will be grouped accordingly.

Operator                    | Associativity
--------------------------- | -------------
`(...)`                     | n/a
unary `-` `!`               | n/a
`as`                        | Left to right
`*` `/` `%`                 | Left to right
`+` `-` `++`                | Left to right
`<<` `>>`                   | Left to right
`&`                         | Left to right
`^`                         | Left to right
`\|`                        | Left to right
`==` `!=` `<` `>` `<=` `>=` | Left to right
`&&`                        | Left to right
`\|\|`                      | Left to right

## Testing and Debugging

DSLX allows specifying tests right in the implementation file via the `test`,
`quickcheck` and `fuzz_test` attributes.

Having test code in the implementation file serves two purposes. It helps to
ensure the code behaves as expected. Additionally, it serves as 'executable'
documentation, similar in spirit to Python docstrings.

### Unit Tests

As in Rust, unit tests are specified by the `test` attribute, as seen below:

```dslx
#[test]
fn test_reverse() {
    assert_eq(rev(u1:1), 1);
    assert_eq(rev(u2:0b01), 0b10);
    assert_eq(rev(u2:0b00), 0b00);
}
```

The DSLX interpreter will execute all functions that are proceeded by a `test`
attribute. These functions should be non-parametric, take no arguments, and
should return a unit-type.

Unless otherwise specified in the implementation's build configs, functions
called by unit tests are also converted to XLS IR and run through the
toolchain's LLVM JIT. The resulting values from the DSLX interpreter and the
LLVM JIT are compared against each other to assert equality. This is to ensure
that DSLX implementations are IR-convertible and that IR translation is correct.

Procs can also be unit-tested using the `#[test]` attribute on a test proc; see
[Testing Procs](#testing-procs) for details.

#### Test Filtering

The DSLX main (runner) binary can also filter what tests are run from a file via
the `--test_filter=REGEXP` flag.

Unit tests run via Bazel can also be filtered via the typical Bazel
`--test_filter` flag; i.e.,

```
bazel test -c opt //xls/dslx/stdlib/tests:apfloat_dslx_test --test_output=streamed
```

selecting one test:

```
bazel test -c opt //xls/dslx/stdlib/tests:apfloat_dslx_test --test_output=streamed --test_filter=one_x_one_plus_one_f32
```

selecting multiple tests to run via regular expression:

```
bazel test -c opt //xls/dslx/stdlib/tests:apfloat_dslx_test --test_output=streamed --test_filter=.*f32.*
```

### QuickCheck

QuickCheck is a [testing framework concept][hughes-paper] founded on
property-based testing. Instead of specifying expected and test values,
QuickCheck asks for properties of the implementation that should hold true
against any input of the specified type(s). In DSLX, we use the `quickcheck`
attribute to designate functions to be run via the toolchain's QuickCheck
framework. Here is an example that complements the unit testing of DSLX's `rev`
implementation from above:

```dslx
#[quickcheck]
fn prop_double_bitreverse(x: u32) -> bool {
    // Check that when we reverse the bits twice we get the original value.
    x == rev(rev(x))
}
```

The DSLX interpreter will execute all functions that are preceded by a
`quickcheck` attribute. These functions should be non-parametric and return a
`bool`. The framework will provide randomized input based on the types of the
arguments to the function (e.g., above, the framework will provided randomized
`u32`'s as `x`).

By default, the framework will run the function against 1000 sets of randomized
inputs. This default may be changed by specifying the `test_count` key in the
`quickcheck` attribute before a particular test:

```dslx-snippet
#[quickcheck(test_count=50000)]
```

The framework also allows programmers to specify a *seed* to use in generating
the random inputs, as opposed to letting the framework pick one. The seed chosen
for production can be found in the execution log.

For determinism, the DSLX interpreter should be run with the `seed` flag:
`./interpreter_main --seed=1234 <DSLX source file>`

#### Exhaustive QuickCheck

For small domains the quickcheck attribute can also be placed in exhaustive mode
via the `exhaustive` attribute:

```dslx
// `u8` space is small enough to check exhaustively.
#[quickcheck(exhaustive)]
fn prop_double_bitreverse(x: u8) -> bool {
    // Check that when we reverse the bits twice we get the original value.
    x == rev(rev(x))
}
```

This is useful when there are small domains where we would prefer exhaustive
stimulus over randomized stimulus. Note that as the space becomes large,
exhaustive concrete-stimulus-based testing becomes implausible, and users should
consider attempting to prove the QuickCheck formally via the
`prove_quickcheck_main` tool.

### Fuzz tests

Fuzz tests are designed to find edge cases and hard-to-reach bugs that standard
unit tests or random QuickCheck might miss. They work by generating a large
number of pseudo-random inputs and are guided by code coverage. DSLX fuzz tests
leverage the [Google FuzzTest](https://github.com/google/fuzztest) framework and
the AOT C++ version of the DSLX code; the LLVM compilation from DSLX IR to LLVM
IR includes coverage information that guides the fuzzer to explore new execution
paths.

This differs from QuickCheck primarily in how inputs are generated and explored.
While QuickCheck generates random inputs based on parameter type to check
properties, the Google FuzzTest framework uses **coverage guidance** to actively
search for inputs that trigger new behaviors or code paths. Fuzz tests are
typically run for longer durations to explore a much larger state space.

#### Property function

The property function is the core of the fuzz test. It takes the
fuzzer-generated inputs as arguments and returns a boolean indicating success
(`true`) or failure (`false`). It should contain the logic to verify that the
system behaves correctly for any valid input.

Although the property function can call `assert!` if the test fails, for best
integration with the testing framework, it isn't recommended.

```dslx-snippet
#[fuzz_test(domains=`u32:0..32, (), [Op::ADD, Op::MUL], (u32:1..10, ())`)]
fn fuzz_tester(x: u32, y: u16, op: Op, pair: (u32, u16)) -> bool {
  true
}
```

In this example:

*   `x` is restricted to the range `u32:0..32`
*   `y` has an "Arbitrary" domain `()`, meaning any `u16` value can be
    generated.
*   `op` is restricted to the elements in the list `[Op::ADD, Op::MUL]`.
*   `pair` is a tuple where the first element is in the range `u32:1..10` and
    the second element is arbitrary.

Another example with a struct parameter:

```dslx-snippet
struct Point {
  x: u32,
  y: u32,
}

#[fuzz_test(domains=`Point { x: u32:0..10, y: u32:10..20 }`)]
fn fuzz_point(p: Point) -> bool {
  p.x < p.y
}
```

In this example, `p` is a `Point` struct where `x` is restricted to the range
`u32:0..10` and `y` is restricted to the range `u32:10..20`.

You can define multiple fuzz test property functions within the same DSLX file.
However, each property function must have its own corresponding `dslx_fuzz_test`
build target in the [BUILD file](#build-targets).

Note: If the `fuzz_test` attribute or its `domains` parameter is omitted, all
parameter domains are considered "arbitrary".

#### Domain specifiers

The following domain specifiers are available.

| Name      | Syntax example           | Description                           |
| --------- | ------------------------ | ------------------------------------- |
| Arbitrary | `()`                     | Any possible value for this parameter |
:           :                          : may be generated, within its bit-size :
| Range     | `u32:1..99`              | End-exclusive range of values will be |
:           :                          : generated for this parameter          :
| Range     | `u32:1..=99`             | End-inclusive range of values will be |
:           :                          : generated for this parameter          :
| ElementOf | `[u32:1, 2, 4]`          | One of the provided values will be    |
:           :                          : used for this parameter               :
| Tuple     | `(u32:1..10, ())`        | Recursive domain for a tuple or array |
:           :                          : parameter                             :
| Struct    | `Point { x: u32:0..10 }` | Recursive domain for a struct         |
:           :                          : parameter                             :

You can specify domains for tuples. This specification is recursive, and you can
use `()` to denote an "Arbitrary" domain for a specific slot in the tuple. The
fuzzer will generate tuples where each element respects its defined domain. For
example, `(u32:0..10, ())` specifies a domain for a pair where the first element
is restricted to 0..10 and the second can be any value of its type.

Similarly, you can specify recursive domains for structs, using the syntax
`StructName { field_name: domain, ... }`. Omit fields to leave them as
"Arbitrary". For example, `Point { x: u32:0..10 }` specifies a domain for a
`Point` where `x` is restricted to `0..10` and `y`, omitted, is arbitrary.

The "Arbitrary" domain applied to `enum` parameters restrains the provided
fuzzed values to the defined values of the `enum`, even if the `enum` is sparse.
For example:

```dslx
enum Op : u3 {
    ADD = 0,
    MUL = 2,
}
```

will never generate 1 or 3 through 7 even though they are valid `u3` values.

#### Derived Struct Domains

For large or nested structs, writing domains inline as struct instances can be
verbose and difficult to read. Instead, you can define "domain structs" using
the `#[fuzz_domain("DomainName")]` attribute on a `struct` definition.

This attribute generates a new struct named `DomainName` that mirrors the
original struct's structure but allows its fields to be assigned domain
specifiers (ranges, arrays, etc.) instead of concrete values. Each instance of
the `DomainName` struct can have different domains for each field. This applies
recursively too.

You can also write DSLX helper functions that return these domain structs to
construct complex, reusable domains.

In this example, we define `MyStruct` and derive `MyStructDomain`. We use a
helper function `create_domain` to construct and return the domain, which is
then used in the `#[fuzz_test]` attribute.

```dslx
#[fuzz_domain("ChildStructDomain")]
struct ChildStruct { a: u32, b: bool }

#[fuzz_domain("ParentStructDomain")]
struct ParentStruct { x: u32, y: bool, child: ChildStruct }

fn create_domain() -> ParentStructDomain {
    ParentStructDomain {
        x: u32:0..10,
        // arbitrary domain, can be omitted:
        y: (),
        // Child structs can have their own domains
        child: ChildStructDomain { a: [u32:0, u32:2], b: [true] },
    }
}

#[fuzz_test(domains=`create_domain()`)]
fn test_flat_struct(s: ParentStruct) -> bool {
    s.x < u32:10 && s.child.b
}
```

#### Fuzzing Array Parameters

Array parameters can be fuzzed using the "Arbitrary" domain `()`, which
generates random values for all elements.

Alternatively, you can specify custom domains for individual elements of the
array by using a **tuple** of domains as the domain specifier for the array
parameter.

The domain tuple is mapped element-wise to the array. The size of the domain
tuple must be less than or equal to the array size. If the domain tuple is
smaller than the array, the remaining array elements are fuzzed using the
"Arbitrary" domain.

##### Examples

**Fuzzing with all elements constrained:**

In this example, we fuzz a 2-element array of `u32` where the first element is
restricted to `0..10` and the second element is restricted to `1..=11`.

```dslx
#[fuzz_test(domains=`(u32:0..10, u32:1..=11)`)]
fn fuzz_custom_array_domain(t: u32[2]) -> bool {
    assert!(t[0] >= u32:0 && t[0] < u32:10, "t0_out_of_range");
    assert!(t[1] >= u32:1 && t[1] <= u32:11, "t1_out_of_range");
    true
}
```

**Fuzzing with partially constrained elements:**

In this example, we fuzz a 2-element array of `FuzzEnum` where only the first
element is constrained to a specific enum value `FuzzEnum::A`, and the second
element is arbitrary. Note the trailing comma in `([FuzzEnum::A],)` to define it
as a 1-tuple.

```dslx
enum FuzzEnum : u2 {
    A = 0,
    B = 1,
    C = 2,
}

#[fuzz_test(domains=`([FuzzEnum::A],)`)]
fn fuzz_enum_array_domain(t: FuzzEnum[2]) -> bool {
    assert_eq(t[0], FuzzEnum::A);
    // t[1] can be any valid FuzzEnum value so we don't assert on it
    true
}
```

**Fuzzing with arbitrary domain:**

You can still use `()` to fuzz the entire array with arbitrary values.

```dslx
#[fuzz_test(domains=`()`)]
fn fuzz_array(x: u32[3]) -> bool {
    x[0] == x[1]
}
```

Of course, you can also use `#[fuzz_test]`, which is equivalent to the above
attribute.

#### BUILD targets

See the
[XLS Bazel Rules Documentation](https://google.github.io/xls/bazel_rules_macros/#dslx_fuzz_test)
for more information.

```build
dslx_library(
  name="code_lib",
  srcs=["code_with_test.x"]
)

dslx_fuzz_test(
  name="example_fuzz_test",
  library=":code_lib",
  test_function="fuzz_tester"
)
```

To run the tests:

```sh
$ bazel test :example_fuzz_test
```

To run fuzz tests in "continuous" mode:

```sh
$ bazel run :example_fuzz_test --config=fuzztest
```

See also the
[Google FuzzTest documentation](https://github.com/google/fuzztest/blob/main/doc/quickstart-bazel.md)
for more details on running fuzz tests.

## Communicating Sequential Processes (AKA procs)

Functions conceptually exist independent of "time". They describe a "feed
forward" dataflow computation; they cannot describe carrying a value forward
over "time steps", and don't have the ability to send messages to other
functions that are also iterating in time.

XLS has a more powerful construct for exactly this additional set of
capabilities, called `proc`s, short for "communicating process". They are in the
tradition of
[Communicating Sequential Processes](https://en.wikipedia.org/wiki/Communicating_sequential_processes),
similar to those seen in Go, Erlang, and various other "actor model" programming
environments.

This is a simple `proc`:

```dslx
#![feature(explicit_state_access)]

proc CountUp {
    output_channel: chan<u32> out,
    state: u32,
}

impl CountUp {
    // Configuration -- we get the output channel when we're instantiated and initialize the proc
    // members, including the initial value for `state`.
    fn new(output_channel: chan<u32> out) -> Self {
        Self { output_channel, state: u32:0 }
    }

    // "Iterate in time" -- reads our state, does some work, and updates the state.
    fn next(self) {
        let state = read(self.state);
        // Send our state to the outside world via the channel.
        send(join(), self.output_channel, state);
        // Calculate and write our new state.
        write(self.state, state + 1);
    }
}
```

This `proc` counts a 32-bit value upwards and sends it out on a channel. To do
things in time, beyond what functions do, you need some connections that work
for sending and receiving messages over time (`chan`) and some state that you
can carry over the course of time (`state`).

A `proc` definition consists of two parts:

1.  A `proc` declaration listing the proc's members: its channel interfaces
    (`chan<T> in` and `chan<T> out`) and its state elements (which are
    implicitly wrapped as `State<T>`).
2.  An `impl` block defining the proc's constructor (conventionally `fn new(...)
    -> Self`, or `pub fn new` when spawned across modules) and its recurrent
    activation method `fn next(self)`. Inside `next(self)`, channel members are
    accessed via `self.<channel>`, while state members are read via
    `read(self.<state>)` and updated for the next activation via
    `write(self.<state>, new_value)`.

### Proc Syntax Template

`proc`s are shaped as follows, generalizing what we saw in `CountUp` above:

```
proc $NAME [$PARAMETRICS] {
    [$MEMBER: $TYPE,]*
}

impl $NAME [$PARAMETRIC_ARGS] {
    [CONST_DEF | TYPE_ALIAS | HELPER_FN]*

    // Note: `new` (or helper functions called from it) can contain `.spawn()`s of other `proc`s.
    fn new($CHAN_OR_ARG, ...) -> Self {
        $CONFIG_BODY
        Self { $MEMBER: $INITIAL_VALUE, ... }
    }

    fn next(self) {
        $NEXT_BODY
    }
}
```

Note that `proc`s can be parameterized, similar to
[parametric structs](#parametric-structs) and
[functions](#parametric-functions), and that the `impl` block can contain
`const` definitions, `type` aliases, and helper functions, which can be
convenient to define within the parameterized scope.

Note that the `new` function (and `.spawn()` calls) is evaluated completely at
compile time (i.e., it is all "constexpr" evaluated) -- this "configuration
time" is a form of elaboration where channels are connected and the
communicating process hierarchy is created.

A `proc` can create a sub-`proc` by constructing it and calling `.spawn()`, and
this "spawning" happens at configuration time, whereas `next` reflects the
"runtime" execution; e.g.,

!!! WARNING
    Though DSLX organizes procs into a tree based on `spawn`s the
    underlying IR does not (yet) do so. This will be added with
    [proc-scoped channels](./design_docs/proc_scoped_channels.md)
    but until then a proc is only considered to be connected to another proc if
    there is some path of channel `recv`s and `send`s through which the two procs
    communicate within their respective `next`s.
    
    This means that 'spawner-procs' - procs which exist only to `spawn` a network
    of other procs with no channels of their own - have somewhat strange
    interactions with optimization. This most often causes spawned procs to be
    removed from opt-ir outputs. This can be worked around by manually setting top
    to a spawned procs. See below for more information.

!!! NOTE
    If one wishes to spawn `proc`s one may use an empty `proc` with only
    `.spawn()` calls in `new`, however one must manually set the `dslx_top` to the
    mangled name of the spawned `proc` and have a separate `xls_ir_opt_ir` target
    for each spawned proc-independent group of procs. This can be used to
    instantiate a `proc` with template parameters. For example see the
    [proc_iota.x](https://github.com/google/xls/tree/main/xls/examples/proc_iota.x) program
    and the
    [associated build targets](https://github.com/google/xls/tree/main/xls/examples/BUILD#L571).
    Note how the `proc`s `spawn`ed by main are manually `opt_ir`d using the mangled
    identifiers in the build-files instead of simply using the existing 'main'
    `proc` to spawn them both. In almost all cases simply picking any random `proc`
    instantiated in the proc-tree of the true `top` to act as `dslx_top` is
    sufficient.

```dslx-snippet
proc Top {
    // Channel where we'll receive values from `CountUp`.
    from_count_up: chan<u32> in,
}

impl Top {
    fn new() -> Self {
        // The "chan" constructor provides send (`out`) and receive (`in`)
        // port halves.
        let (s, r) = chan<u32>("my_chan");
        // Instantiate the `CountUp` proc which will talk to us using this channel half.
        CountUp::new(s).spawn();
        // Initialize our member using the receive half of the channel we created.
        Self { from_count_up: r }
    }

    // Receive the values sent from the `CountUp` proc we instantiated in
    // `new` and trace them out to logging.
    fn next(self) {
        let (tok, got) = recv(join(), self.from_count_up);
        trace_fmt!("CountUp gave: {}", got);
    }
}
```

### Testing Procs

A `proc` can be unit-tested in the DSLX interpreter by annotating a test `proc`
with the `#[test]` attribute. A test proc's `new` constructor must accept a
single `terminator: chan<bool> out` argument, spawn the proc(s) under test, and
send `true` (on success) or `false` (on failure) on `terminator` in `next` when
the test completes:

```dslx
#![feature(explicit_state_access)]

proc CountUp {
    output_channel: chan<u32> out,
    state: u32,
}

impl CountUp {
    fn new(output_channel: chan<u32> out) -> Self {
        Self { output_channel, state: u32:0 }
    }

    fn next(self) {
        let state = read(self.state);
        send(join(), self.output_channel, state);
        write(self.state, state + 1);
    }
}

#[test]
proc CountUpTest {
    terminator: chan<bool> out,
    from_count_up: chan<u32> in,
}

impl CountUpTest {
    fn new(terminator: chan<bool> out) -> Self {
        let (s, r) = chan<u32>("my_chan");
        CountUp::new(s).spawn();
        Self { terminator, from_count_up: r }
    }

    fn next(self) {
        let (tok, got) = recv(join(), self.from_count_up);
        assert_eq(got, u32:0);
        let (tok, got) = recv(tok, self.from_count_up);
        assert_eq(got, u32:1);
        send(tok, self.terminator, true);
    }
}
```

The `#[test]` attribute on a `proc` also supports an optional
`expected_fail_label` parameter (e.g.
`#[test(expected_fail_label="my_label")]`). This allows writing proc tests that
are expected to fail due to a specific `assert!` or `fail!` condition. The
parameter value must match the label on the failing assertion; if a failure with
the matching label occurs, the test is treated as successful, and if no such
failure occurs, the test is treated as failed.

[^usebeforedef]: Otherwise there'd be a use-before-definition error.
[hughes-paper]: https://www.cs.tufts.edu/~nr/cs257/archive/john-hughes/quick.pdf
