# Copyright 2021 The XLS Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""This module contains helpers for XLS build rules."""

load(
    "//xls/build_rules:xls_providers.bzl",
    "ConvIrInfo",
    "DslxInfo",
    "IrFileInfo",
    "OptIrArgInfo",
)

def append_default_to_args(arguments, default_arguments):
    """Returns a dictionary with the default arguments appended to the arguments.

    Example:
      1) All default arguments are appended.
        Input:
          arguments = {"argument1": "42", "argument2": "binary"}
          default_arguments = {"argument3": "hello", "argument4": "world"}
          append_default_to_args(arguments, default_arguments)

        Output:
            {"argument1": "42", "argument2": "binary", "argument3": "hello",
             "argument4": "world"}
      2) Some default arguments are appended.
        Input:
          arguments = {"argument1": "42", "argument2": "binary"}
          default_arguments = {"argument2": "hello", "argument3": "world"}
          append_default_to_args(arguments, default_arguments)

        Output:
            {"argument1": "42", "argument2": "binary", "argument3": "world"}
      3) No default arguments are appended.
        Input:
          arguments = {"argument1": "42", "argument2": "binary"}
          default_arguments = {"argument1": "hello", "argument2": "world"}
          append_default_to_args(arguments, default_arguments)

        Output:
            {"argument1": "42", "argument2": "binary"}

    Args:
      arguments: A dictionary of arguments where the key is the argument name
        and the value is the value of the argument.
      default_arguments: A dictionary of arguments where the key is the argument
        name and the value is the value of the argument.
    Returns:
      A newly created dictionary with the default_arguments append to the
      arguments.
    """

    # Append to arguments
    my_args = dict(arguments)
    for key in default_arguments.keys():
        my_args.setdefault(key, default_arguments[key])
    return my_args

def is_args_valid(arguments, valid_arguments):
    """Validates a dictionary of arguments with a list of valid arguments.

    If an argument has a key that is not a valid argument, an error is thrown.
    Otherwise, the function returns True.

    Example:
      1) Simple use case.
        Input:
          arguments = {"argument1": "42", "argument2": "binary"}
          valid_arguments = {"argument1", "argument2", "arguments3"}
          is_args_valid(arguments, valid_arguments)

        Output:
            True
      2) An invalid argument.
        Input:
          arguments = {"argument1": "42", "argument2": "binary"}
          valid_arguments = {"argument1"}
          is_args_valid(arguments, valid_arguments)

        Output (error with message):
            Unrecognized argument: argument2.

    Args:
      arguments: A dictionary of arguments where the key is the argument name
        and the value is the value of the argument.
      valid_arguments: A list of valid arguments names.

    Returns:
      If an argument has a key that is not a valid argument, an error is thrown.
      Otherwise, the function returns True.
    """
    for flag_name in arguments:
        if flag_name not in valid_arguments:
            fail("Unrecognized argument: %s." % flag_name)
    return True

def args_to_string(arguments, limit_list = None):
    """Returns a string representation of the arguments.

    The macro builds a string representation of the arguments.

    Example:
      1) Simple use case.
        Input:
          arguments = {"argument1": "42", "argument2": "binary"}
          args_to_string(arguments)

        Output:
            --argument1=42 --argument2=binary

    Args:
      arguments: A dictionary of arguments where the key is the argument name
        and the value is the value of the argument.
      limit_list: A list tuple of values to include in the output. If None all are returned.
    Returns:
      A string representation of the arguments.
    """

    # Add arguments
    my_args = ""
    for flag_name in arguments:
        if limit_list == None or flag_name in limit_list:
            my_args += " --%s=%s" % (flag_name, arguments[flag_name])
    return my_args

def append_cmd_line_args_to(cmd):
    """Appends the syntax for command line arguments ('"$@"') to the cmd.

    Args:
      cmd: A string representing the command.

    Returns:
      'cmd' with the syntax for command line arguments ('"$@"') appended.
    """
    return cmd + ' "$@"'

def get_output_filename_value(ctx, output_attr_name, default_filename):
    """Returns the filename for an output attribute within the context.

    If the output_attr_name is defined in the context, the function returns
    the value of the output_attr_name. Otherwise, the function returns the
    default_filename.

    Args:
      ctx: The current rule's context object.
      output_attr_name: The name of the output attribute.
      default_filename: The default filename.

    Returns:
      The filename for an output attribute within the context.
    """
    attribute_value = getattr(ctx.attr, output_attr_name)
    if attribute_value:
        return attribute_value.name
    else:
        return default_filename

def split_filename(filename):
    """Returns the basename and extension of a given filename.

    The basename and extension are distinguished using the rightmost dot (.).
    For example, "a.file.name.ext" the basename is equivalent to "a.file.name"
    and the extension is equivalent to "ext". If there is no dot in the
    filename, the basename is equivalent to the filename, and the extension is
    equivalent to 'None'.

    Args:
      filename: The filename.

    Returns:
      The filename for an output attribute within the context.
    """
    if "." not in filename:
        return [filename, None]
    return filename.rsplit(".", 1)

def get_src_like_ir_file_for_xls(attr, files_attr):
    """Returns the src IR file from a ctx.

    If attr is a IrFileInfo it returns that otherwise returns the single file in the files_attr.

    Args:
      attr: The attribute to check for an IrFileInfo.
      files_attr: The files to check for a single file.

    Returns:
      The src IrFileInfo for the current rule.
    """
    if IrFileInfo in attr:
        return attr[IrFileInfo]
    elif len(files_attr) == 1:
        return IrFileInfo(ir_file = files_attr[0])
    else:
        fail(msg = "Expected exactly one \"src\" file, found " + str(len(files_attr)))

def get_src_ir_for_xls(ctx):
    """Returns the src IR file from a ctx.

    Assumes the ctx has a `src` attr, with an IrFileInfo, or exactly one file.

    If no supported provider is available, fails unless the `src` contains exactly one file.

    Args:
      ctx: The current rule's context object.

    Returns:
      The src IrFileInfo for the current rule.
    """
    return get_src_like_ir_file_for_xls(ctx.attr.src, ctx.files.src)

def get_original_input_files_for_xls(ctx):
    """Returns the src IR file from a ctx.

    Assumes the ctx has a `src` attr, with a ConvIrInfo provider, or some number
    of files.  If the providers are available, uses the appropriate field for
    the source file.

    Args:
      ctx: The current rule's context object.

    Returns:
      The files for the current rule.
    """

    if ConvIrInfo in ctx.attr.src:
        return ctx.attr.src[ConvIrInfo].original_input_files
    else:
        return ctx.files.src

def get_input_infos(value):
    """Returns the ConvIrInfo and OptIrInfo if present.

    Args:
      value: A source attribute.

    Returns:
      A list of ConvIrInfo and OptIrInfo if present.
    """
    out = []
    if OptIrArgInfo in value:
        out.append(value[OptIrArgInfo])
    if ConvIrInfo in value:
        out.append(value[ConvIrInfo])
    return out

def get_runfiles_for_xls(ctx, additional_runfiles_list, additional_files_list):
    """Returns the runfiles from a ctx.

    Returns a runfiles object with the runfiles containing the files
    from the 'srcs', 'deps', 'data' and 'library' attributes, and the
    additional runfiles in 'additional_runfiles_list', and the files in
    'additional_files_list'.

    Args:
      ctx: The current rule's context object.
      additional_runfiles_list: Additional runfiles to be appended to the
        runfiles.
      additional_files_list: Additional files to be appended to the
        runfiles.

    Returns:
      The runfiles from a ctx.
    """
    if type(additional_runfiles_list) != type([]):
        fail("Argument 'additional_runfiles_list' from macro " +
             "'get_runfiles_from_dslx' must be of 'list' type.")
    if type(additional_files_list) != type([]):
        fail("Argument 'additional_files_list' from macro " +
             "'get_runfiles_from_dslx' must be of 'list' type.")
    runfiles = ctx.runfiles(files = getattr(ctx.files, "data", []) +
                                    getattr(ctx.files, "srcs", []) +
                                    additional_files_list)
    transitive_runfiles = additional_runfiles_list

    library = []
    if getattr(ctx.attr, "library", None):
        library = [ctx.attr.library]
    for runfiles_attr in (
        getattr(ctx.attr, "srcs", []),
        getattr(ctx.attr, "deps", []),
        getattr(ctx.attr, "data", []),
        library,
    ):
        for target in runfiles_attr:
            transitive_runfiles.append(target[DefaultInfo].default_runfiles)

    runfiles = runfiles.merge_all(transitive_runfiles)
    return runfiles

def get_transitive_built_files_for_xls(ctx, additional_target_list = []):
    """Returns the transitive built files from a ctx.

    Returns the transitive built files from the targets listed in
    1) the additional_target_list parameter and 2) the 'srcs', 'deps', 'data'
    and 'library' attributes.

    Args:
      ctx: The current rule's context object.
      additional_target_list: Additional targets to extract transitive built
        files.

    Returns:
      The transitive built files from a ctx.
    """
    transitive_built_files = []

    library = []
    if getattr(ctx.attr, "library", None):
        library = [ctx.attr.library]
    for transitive_built_files_attr in (
        getattr(ctx.attr, "srcs", []),
        getattr(ctx.attr, "deps", []),
        getattr(ctx.attr, "data", []),
        library,
        additional_target_list,
    ):
        for target in transitive_built_files_attr:
            transitive_built_files.append(target[DefaultInfo].files)

    if not transitive_built_files:
        return None

    return transitive_built_files

def _count_trailing(full, piece):
    """Counts the number of trailing occurrences of 'piece' in 'full'.

    Args:
      full: The string to search within.
      piece: The character or substring to count at the end of 'full'.

    Returns:
      The number of times 'piece' appears at the end of 'full'.
    """
    i = 0
    for x in reversed(full.elems()):
        if x != piece:
            return i
        i += 1
    return i

def fixup_extra_args(inp):
    """Fixes up extra arguments by concatenating those ending in a single backslash.

    Iterates through the input list of strings. If an element ends with a single
    backslash, it is concatenated with the *next* element using a comma.
    Elements ending with double backslashes are treated as normal.

    Example:
      fixup_extra_args(["--a=1", "--b=c=4\\", "d=2", "--c=3"]) -> ["--a=1", "--b=c=4,d=2", "--c=3"]
      fixup_extra_args(["--a=\\", "--b=\\", "2"]) -> ["--a=, --b=,2"]
      fixup_extra_args(["--a=\\\\", "--b=2"]) -> ["--a=\\\\", "--b=2"]

    Args:
      inp: A list of strings representing command line arguments.

    Returns:
      A list of strings with backslash-escaped arguments concatenated.
    """
    res = []
    for v in inp:
        if not res or _count_trailing(full = res[-1], piece = "\\") % 2 == 0:
            # No previous element or last element doesn't end with an escaped '\'.
            res.append(v)
        else:
            res[-1] = res[-1][:-1] + "," + v
    return res

def get_dslx_module_scope_for_file(f):
    """Returns the canonical dot-separated module ID for a DSLX source File.

    Derives the module scope by stripping the file's search path roots
    (f.root.path and f.owner.workspace_root) from f.path, stripping the .x
    extension, and replacing '/' with '.'.

    Args:
      f: A DSLX source File.

    Returns:
      The dot-separated module scope string.
    """
    path = f.path
    if f.root.path and path.startswith(f.root.path + "/"):
        path = path[len(f.root.path) + 1:]
    if (
        f.owner and
        f.owner.workspace_root and
        path.startswith(f.owner.workspace_root + "/")
    ):
        path = path[len(f.owner.workspace_root) + 1:]
    if path.endswith(".x"):
        path = path[:-2]
    path = path.lstrip("./")
    return path.replace("/", ".")

def format_scoped_configured_values(srcs, configured_values_dict):
    """Formats target configured_values dict into ['key@mod_1+...+mod_n:value'].

    Args:
      srcs: A list of DSLX source Files belonging to the target.
      configured_values_dict: A dictionary of key/value configured overrides.

    Returns:
      A list of formatted module-scoped configured_values strings.
    """
    if not configured_values_dict or not srcs:
        return []
    scope_str = "+".join([get_dslx_module_scope_for_file(s) for s in srcs])
    return [
        "{}@{}:{}".format(k, scope_str, v)
        for k, v in configured_values_dict.items()
    ]

def collect_dslx_configured_values(ctx):
    """Collects transitive and direct configured_values for a DSLX target.

    Args:
      ctx: The current rule's context object.

    Returns:
      A list of formatted configured_values strings ('key@mod_1+...+mod_n:value'
      followed by 'key:value').
    """
    dep_depsets = []
    lib_scope_str = ""
    if getattr(ctx.attr, "library", None) and DslxInfo in ctx.attr.library:
        dep_depsets.append(ctx.attr.library[DslxInfo].configured_values)
        lib_srcs = ctx.attr.library[DslxInfo].target_dslx_source_files
        if lib_srcs:
            lib_scope_str = "+".join([
                get_dslx_module_scope_for_file(s)
                for s in lib_srcs
            ])
    if getattr(ctx.attr, "dep", None) and DslxInfo in ctx.attr.dep:
        dep_depsets.append(ctx.attr.dep[DslxInfo].configured_values)
    for dep in getattr(ctx.attr, "deps", []):
        if DslxInfo in dep:
            dep_depsets.append(dep[DslxInfo].configured_values)

    direct_dict = getattr(ctx.attr, "configured_values", {})
    overridden_scoped_lhs = {}
    for k in direct_dict:
        overridden_scoped_lhs[k] = True
        if lib_scope_str:
            overridden_scoped_lhs["{}@{}".format(k, lib_scope_str)] = True

    transitive_scoped = []
    for entry in depset(transitive = dep_depsets).to_list():
        lhs = entry.split(":", 1)[0]
        if lhs not in overridden_scoped_lhs:
            transitive_scoped.append(entry)

    unscoped = []
    for k, v in direct_dict.items():
        unscoped.append("{}:{}".format(k, v))
    return transitive_scoped + unscoped
