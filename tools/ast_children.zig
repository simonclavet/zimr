//! ast_children - every child of a node of Zig's syntax tree, in one place for the tools that walk it.
//!
//! `allChildren` is what the linter's walks stand on (`zimrlint.zig`, `stale_pointers.zig`): a walk built on it cannot
//! be blind anywhere, for its switch names every tag there is.

const std = @import("std");
const Ast = std.zig.Ast;
const Index = Ast.Node.Index;

/// Where `allChildren` keeps the children it cannot point into the AST for: the irregular ones (a condition, a
/// callee, a type expression...) and the one- or two-node buffers std's `full*` helpers fill for their short forms.
pub const ChildBuffer = struct {
    fixed: [8]Index = undefined,
    helper: [2]Index = undefined,
};

/// A node's children in two runs: `fixed`, the irregular children, then `list`, the list-shaped run - arguments,
/// statements, members, elements, prongs, inputs, parameters - straight from the AST or from a helper's buffer.
pub const ChildIterator = struct {
    fixed: []const Index,
    list: []const Index = &.{},
    next_index: usize = 0,

    pub fn next(self: *ChildIterator) ?Index {
        if (self.next_index < self.fixed.len) {
            self.next_index += 1;
            return self.fixed[self.next_index - 1];
        }
        const list_index: usize = self.next_index - self.fixed.len;
        if (list_index < self.list.len) {
            self.next_index += 1;
            return self.list[list_index];
        }
        return null;
    }
};

/// Fills `ChildBuffer.fixed`: present children only.
const FixedChildren = struct {
    buffer: *[8]Index,
    count: usize = 0,

    fn add(self: *FixedChildren, child: Index) void {
        self.buffer[self.count] = child;
        self.count += 1;
    }

    fn addOptional(self: *FixedChildren, child: Ast.Node.OptionalIndex) void {
        if (child.unwrap()) |present| {
            self.add(present);
        }
    }

    fn done(self: FixedChildren, list: []const Index) ChildIterator {
        return .{ .fixed = self.buffer[0..self.count], .list = list };
    }
};

/// EVERY child node of `node` - no exceptions, so a walk built on it cannot be blind anywhere. An EXHAUSTIVE switch
/// over `Ast.Node.Tag` with NO `else` arm: a tag a future Zig adds is a compile error here, not a silent hole (the
/// holes `childNodes` collected, one per incident, are the reason this exists). Composite shapes go through std's
/// `full*` helpers, which decode every variant of a family; simple shapes read their node data directly.
pub fn allChildren(ast: *const Ast, node: Index, buffer: *ChildBuffer) ChildIterator {
    var fixed: FixedChildren = .{ .buffer = &buffer.fixed };
    const data: Ast.Node.Data = ast.nodeData(node);
    switch (ast.nodeTag(node)) {
        .root => return fixed.done(ast.rootDecls()),
        // Nothing below a leaf: literals, identifiers, error sets and multiline strings are tokens.
        .anyframe_literal,
        .char_literal,
        .number_literal,
        .unreachable_literal,
        .identifier,
        .enum_literal,
        .string_literal,
        .error_value,
        .multiline_string_literal,
        .error_set_decl,
        => return fixed.done(&.{}),
        // One operand.
        .bool_not,
        .negation,
        .bit_not,
        .negation_wrap,
        .address_of,
        .@"try",
        .optional_type,
        .deref,
        .@"suspend",
        .@"resume",
        .@"comptime",
        .@"nosuspend",
        .@"defer",
        .@"errdefer",
        => fixed.add(data.node),
        .field_access, .unwrap_optional, .grouped_expression, .asm_input => fixed.add(data.node_and_token[0]),
        .asm_output => fixed.addOptional(data.opt_node_and_token[0]),
        .anyframe_type => fixed.add(data.token_and_node[1]),
        .@"return" => fixed.addOptional(data.opt_node),
        .@"break", .@"continue" => fixed.addOptional(data.opt_token_and_opt_node[1]),
        .test_decl => fixed.add(data.opt_token_and_node[1]),
        // Two operands: every binary operator, assignment, comparison, `catch`, `orelse`, `a[i]`, `a!b`, `[n]T`.
        .@"catch",
        .@"orelse",
        .equal_equal,
        .bang_equal,
        .less_than,
        .greater_than,
        .less_or_equal,
        .greater_or_equal,
        .assign,
        .assign_mul,
        .assign_div,
        .assign_mod,
        .assign_add,
        .assign_sub,
        .assign_shl,
        .assign_shl_sat,
        .assign_shr,
        .assign_bit_and,
        .assign_bit_xor,
        .assign_bit_or,
        .assign_mul_wrap,
        .assign_add_wrap,
        .assign_sub_wrap,
        .assign_mul_sat,
        .assign_add_sat,
        .assign_sub_sat,
        .merge_error_sets,
        .mul,
        .div,
        .mod,
        .mul_wrap,
        .mul_sat,
        .add,
        .sub,
        .cat,
        .add_wrap,
        .sub_wrap,
        .add_sat,
        .sub_sat,
        .shl,
        .shl_sat,
        .shr,
        .bit_and,
        .bit_xor,
        .bit_or,
        .bool_and,
        .bool_or,
        .array_access,
        .error_union,
        .switch_range,
        .fn_decl,
        => {
            const left: Index, const right: Index = data.node_and_node;
            fixed.add(left);
            fixed.add(right);
        },
        .for_range => {
            const start: Index, const end: Ast.Node.OptionalIndex = data.node_and_opt_node;
            fixed.add(start);
            fixed.addOptional(end);
        },
        .simple_var_decl, .local_var_decl, .global_var_decl, .aligned_var_decl => {
            const declaration: Ast.full.VarDecl = ast.fullVarDecl(node).?;
            fixed.addOptional(declaration.ast.type_node);
            fixed.addOptional(declaration.ast.align_node);
            fixed.addOptional(declaration.ast.addrspace_node);
            fixed.addOptional(declaration.ast.section_node);
            fixed.addOptional(declaration.ast.init_node);
        },
        .assign_destructure => {
            const destructure: Ast.full.AssignDestructure = ast.assignDestructure(node);
            fixed.add(destructure.ast.value_expr);
            return fixed.done(destructure.ast.variables);
        },
        .container_field_init, .container_field_align, .container_field => {
            const field: Ast.full.ContainerField = ast.fullContainerField(node).?;
            fixed.addOptional(field.ast.type_expr);
            fixed.addOptional(field.ast.align_expr);
            fixed.addOptional(field.ast.value_expr);
        },
        .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
            var param_buffer: [1]Index = undefined;
            const proto: Ast.full.FnProto = ast.fullFnProto(&param_buffer, node).?;
            fixed.addOptional(proto.ast.return_type);
            fixed.addOptional(proto.ast.align_expr);
            fixed.addOptional(proto.ast.addrspace_expr);
            fixed.addOptional(proto.ast.section_expr);
            fixed.addOptional(proto.ast.callconv_expr);
            // A one-parameter form keeps its parameter in the helper's buffer: copy it into ours.
            if (proto.ast.params.len == 1 and proto.ast.params.ptr == &param_buffer) {
                buffer.helper[0] = param_buffer[0];
                return fixed.done(buffer.helper[0..1]);
            }
            return fixed.done(proto.ast.params);
        },
        .if_simple, .@"if" => {
            const branch: Ast.full.If = ast.fullIf(node).?;
            fixed.add(branch.ast.cond_expr);
            fixed.add(branch.ast.then_expr);
            fixed.addOptional(branch.ast.else_expr);
        },
        .while_simple, .while_cont, .@"while" => {
            const loop: Ast.full.While = ast.fullWhile(node).?;
            fixed.add(loop.ast.cond_expr);
            fixed.addOptional(loop.ast.cont_expr);
            fixed.add(loop.ast.then_expr);
            fixed.addOptional(loop.ast.else_expr);
        },
        .for_simple, .@"for" => {
            const loop: Ast.full.For = ast.fullFor(node).?;
            fixed.add(loop.ast.then_expr);
            fixed.addOptional(loop.ast.else_expr);
            return fixed.done(loop.ast.inputs);
        },
        .@"switch", .switch_comma => {
            const choice: Ast.full.Switch = ast.fullSwitch(node).?;
            fixed.add(choice.ast.condition);
            return fixed.done(choice.ast.cases);
        },
        .switch_case_one, .switch_case_inline_one, .switch_case, .switch_case_inline => {
            const prong: Ast.full.SwitchCase = ast.fullSwitchCase(node).?;
            fixed.add(prong.ast.target_expr);
            return fixed.done(prong.ast.values);
        },
        .call_one, .call_one_comma, .call, .call_comma => {
            const call: Ast.full.Call = ast.fullCall(buffer.helper[0..1], node).?;
            fixed.add(call.ast.fn_expr);
            return fixed.done(call.ast.params);
        },
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            return fixed.done(ast.builtinCallParams(&buffer.helper, node).?);
        },
        .block_two, .block_two_semicolon, .block, .block_semicolon => {
            return fixed.done(ast.blockStatements(&buffer.helper, node).?);
        },
        .struct_init_one,
        .struct_init_one_comma,
        .struct_init_dot_two,
        .struct_init_dot_two_comma,
        .struct_init_dot,
        .struct_init_dot_comma,
        .struct_init,
        .struct_init_comma,
        => {
            const literal: Ast.full.StructInit = ast.fullStructInit(&buffer.helper, node).?;
            fixed.addOptional(literal.ast.type_expr);
            return fixed.done(literal.ast.fields);
        },
        .array_init_one,
        .array_init_one_comma,
        .array_init_dot_two,
        .array_init_dot_two_comma,
        .array_init_dot,
        .array_init_dot_comma,
        .array_init,
        .array_init_comma,
        => {
            const literal: Ast.full.ArrayInit = ast.fullArrayInit(&buffer.helper, node).?;
            fixed.addOptional(literal.ast.type_expr);
            return fixed.done(literal.ast.elements);
        },
        .container_decl,
        .container_decl_trailing,
        .container_decl_two,
        .container_decl_two_trailing,
        .container_decl_arg,
        .container_decl_arg_trailing,
        .tagged_union,
        .tagged_union_trailing,
        .tagged_union_two,
        .tagged_union_two_trailing,
        .tagged_union_enum_tag,
        .tagged_union_enum_tag_trailing,
        => {
            const container: Ast.full.ContainerDecl = ast.fullContainerDecl(&buffer.helper, node).?;
            fixed.addOptional(container.ast.arg);
            return fixed.done(container.ast.members);
        },
        .array_type, .array_type_sentinel => {
            const array: Ast.full.ArrayType = ast.fullArrayType(node).?;
            fixed.add(array.ast.elem_count);
            fixed.addOptional(array.ast.sentinel);
            fixed.add(array.ast.elem_type);
        },
        .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
            const pointer: Ast.full.PtrType = ast.fullPtrType(node).?;
            fixed.addOptional(pointer.ast.align_node);
            fixed.addOptional(pointer.ast.addrspace_node);
            fixed.addOptional(pointer.ast.sentinel);
            fixed.addOptional(pointer.ast.bit_range_start);
            fixed.addOptional(pointer.ast.bit_range_end);
            fixed.add(pointer.ast.child_type);
        },
        .slice_open, .slice, .slice_sentinel => {
            const slice: Ast.full.Slice = ast.fullSlice(node).?;
            fixed.add(slice.ast.sliced);
            fixed.add(slice.ast.start);
            fixed.addOptional(slice.ast.end);
            fixed.addOptional(slice.ast.sentinel);
        },
        .asm_simple, .@"asm" => {
            const assembly: Ast.full.Asm = ast.fullAsm(node).?;
            fixed.add(assembly.ast.template);
            fixed.addOptional(assembly.ast.clobbers);
            return fixed.done(assembly.ast.items);
        },
    }
    return fixed.done(&.{});
}
