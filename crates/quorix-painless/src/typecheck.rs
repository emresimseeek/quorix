//! Static type checker and compile-time allowlist enforcement for Painless.
//!
//! The checker implements Painless's arity-only method dispatch, Java integer
//! division and binary numeric promotion, structural `==` versus reference
//! `===` typing, regex operator typing, and context-specific globals/returns.
//! It never executes script code: every allowlist or type violation is reported
//! as a structured [`CompileError`] before any runtime stage.

use std::collections::{HashMap, HashSet};

use crate::allowlist::{
    self, AllowlistError, canonical_class_name, global_type, is_assignable, resolve_constructor,
    resolve_field, resolve_method, type_from_class_name,
};
use crate::ast::{
    AssignOp, BinaryOp, Block, CatchClause, Expr, FunctionDecl, LambdaBody, Literal, MapEntry,
    PostfixOp, Script, Stmt, TypeRef, UnaryOp, VarDecl,
};
use crate::context::{ReturnConstraint, ScriptContext};
use crate::error::{CompileError, CompileResult};
use crate::ir::{
    PainlessType, ResolvedField, ResolvedMethod, TypedBlock, TypedCatchClause, TypedExpr,
    TypedExprKind, TypedFunctionDecl, TypedLambdaBody, TypedLambdaParameter, TypedMapEntry,
    TypedParameter, TypedScript, TypedStmt, TypedVarDecl, TypedVarDeclarator, UNKNOWN_DOC_METHOD,
};
use crate::parser::parse;
use crate::token::Span;
use crate::value::{DefValue, ValueTag};

mod unused;

/// Input accepted by [`typecheck`] / [`compile_to_ir`]: a pre-parsed AST or
/// Painless source text.
pub trait IntoScript {
    /// Converts this input into a parsed [`Script`].
    fn into_script(self) -> CompileResult<Script>;
}

impl IntoScript for Script {
    fn into_script(self) -> CompileResult<Script> {
        Ok(self)
    }
}

impl IntoScript for &Script {
    fn into_script(self) -> CompileResult<Script> {
        Ok(self.clone())
    }
}

impl IntoScript for &str {
    fn into_script(self) -> CompileResult<Script> {
        parse(self)
    }
}

impl IntoScript for String {
    fn into_script(self) -> CompileResult<Script> {
        parse(&self)
    }
}

impl IntoScript for &String {
    fn into_script(self) -> CompileResult<Script> {
        parse(self.as_str())
    }
}

/// Type-checks a Painless script against `context` and returns its typed IR.
pub fn typecheck<I: IntoScript>(input: I, context: ScriptContext) -> CompileResult<TypedScript> {
    let script = input.into_script()?;
    let mut checker = TypeChecker::new(context);
    let first = checker.check_script(&script);
    let typed = match first {
        Ok(typed) if !typed.extended => typed,
        first => {
            // Calls on `def` values can reach more methods than the first round assumed.
            let mut checker = TypeChecker::new(context);
            checker.extended = true;
            checker.open_returns = true;
            checker.check_script(&script).or(first)?
        }
    };
    unused::check_statements(&script)?;
    Ok(typed)
}

/// Parses (when needed), validates the allowlist, and produces typed IR.
pub fn compile_to_ir<I: IntoScript>(
    input: I,
    context: ScriptContext,
) -> CompileResult<TypedScript> {
    typecheck(input, context)
}

/// Internal static value metadata. `ty` is the public [`PainlessType`] stamped
/// on the IR; `element` retains array element information for indexing/checks.
#[derive(Debug, Clone)]
struct ValueMeta {
    ty: PainlessType,
    element: Option<Box<ValueMeta>>,
}

impl ValueMeta {
    fn simple(ty: PainlessType) -> Self {
        Self { ty, element: None }
    }

    fn array_of(element: ValueMeta) -> Self {
        Self {
            ty: PainlessType::Array,
            element: Some(Box::new(element)),
        }
    }

    fn unboxed_kind(&self) -> crate::ir::UnboxedKind {
        self.ty.unboxed_kind()
    }
}

#[derive(Debug, Clone)]
struct ExprResult {
    expr: TypedExpr,
    meta: ValueMeta,
}

impl ExprResult {
    fn new(kind: TypedExprKind, meta: ValueMeta, span: Span) -> Self {
        let ty = meta.ty.clone();
        Self {
            expr: TypedExpr::new(kind, ty, span),
            meta,
        }
    }
}

#[derive(Debug, Clone)]
struct FunctionSig {
    name: String,
    arity: usize,
    return_ty: PainlessType,
    param_tys: Vec<PainlessType>,
}

#[derive(Debug, Clone)]
struct LocalBinding {
    meta: ValueMeta,
    captured: bool,
    mutated: bool,
}

#[derive(Debug, Clone)]
struct LambdaCaptureScope {
    /// Scope stack length when entering this lambda (locals at index `< scope_depth` are outer).
    scope_depth: usize,
    /// Outer local names captured by this lambda in encounter order.
    captures: Vec<String>,
}

#[derive(Debug, Clone)]
enum ReturnTarget {
    Script(ScriptContext),
    Function {
        name: String,
        return_ty: PainlessType,
    },
    Lambda,
}

/// Stateful static type checker for one script compilation.
pub struct TypeChecker {
    context: ScriptContext,
    scopes: Vec<HashMap<String, LocalBinding>>,
    lambda_scopes: Vec<LambdaCaptureScope>,
    functions: Vec<FunctionSig>,
    return_targets: Vec<ReturnTarget>,
    loop_depth: usize,
    has_top_level_return: bool,
    top_level_return_type: Option<PainlessType>,
    /// Whether the script uses something that only the interpreter has.
    extended: bool,
    /// Whether a call on a `def` value is a `def` when the classes disagree about its type.
    open_returns: bool,
    /// `def` variables that hold an object of the library.
    object_locals: HashSet<String>,
}

impl TypeChecker {
    /// Creates a checker bound to `context`.
    #[must_use]
    pub fn new(context: ScriptContext) -> Self {
        Self {
            context,
            scopes: vec![HashMap::new()],
            lambda_scopes: Vec::new(),
            functions: Vec::new(),
            return_targets: vec![ReturnTarget::Script(context)],
            loop_depth: 0,
            has_top_level_return: false,
            top_level_return_type: None,
            extended: false,
            open_returns: false,
            object_locals: HashSet::new(),
        }
    }

    /// Type-checks a parsed script.
    pub fn check_script(&mut self, script: &Script) -> CompileResult<TypedScript> {
        self.prescan_functions(&script.statements)?;
        let mut typed_statements = Vec::with_capacity(script.statements.len());
        for stmt in &script.statements {
            typed_statements.push(self.check_stmt(stmt)?);
        }
        let last_expr = match typed_statements.last() {
            Some(TypedStmt::Expr { expr, .. }) => Some((expr.ty.clone(), expr.span)),
            _ => None,
        };
        if !self.has_top_level_return
            && let Some((ty, span)) = &last_expr
        {
            match self.context.return_constraint() {
                ReturnConstraint::Numeric | ReturnConstraint::Boolean => {
                    self.validate_script_return(ty, *span, true)?;
                }
                ReturnConstraint::Void => {
                    if self.context == ScriptContext::Derived && !matches!(ty, PainlessType::Void) {
                        return Err(self.error(
                            *span,
                            format!(
                                "context 'derived' expects a void script and does not allow a return value (got '{ty}'); use emit(...) for derived fields"
                            ),
                            ty.name(),
                        ));
                    }
                }
                ReturnConstraint::Any => {}
            }
        }
        let result_type = self
            .top_level_return_type
            .clone()
            .or_else(|| last_expr.map(|(ty, _)| ty));
        Ok(TypedScript {
            statements: typed_statements,
            context: self.context,
            result_type,
            extended: self.extended,
            span: script.span,
        })
    }

    fn error(
        &self,
        span: Span,
        reason: impl Into<String>,
        snippet: impl Into<String>,
    ) -> CompileError {
        let snippet = snippet.into();
        let snippet = if snippet.is_empty() {
            "<script>".to_owned()
        } else {
            snippet
        };
        CompileError::from_span(span, reason, snippet)
    }

    fn map_allowlist_error(&self, span: Span, snippet: &str, err: AllowlistError) -> CompileError {
        self.error(span, err.to_string(), snippet)
    }

    // ---------------------------------------------------------------------
    // Scopes and function declarations
    // ---------------------------------------------------------------------

    fn lookup_local(&self, name: &str) -> Option<ValueMeta> {
        for scope in self.scopes.iter().rev() {
            if let Some(binding) = scope.get(name) {
                return Some(binding.meta.clone());
            }
        }
        None
    }

    fn is_local(&self, name: &str) -> bool {
        self.scopes
            .iter()
            .rev()
            .any(|scope| scope.contains_key(name))
    }

    fn define_local(&mut self, name: &str, meta: ValueMeta, span: Span) -> CompileResult<()> {
        // A nested block cannot shadow a variable of an enclosing one.
        if self.is_local(name) {
            return Err(self.error(
                span,
                format!("variable '{name}' is already defined in this scope"),
                name,
            ));
        }
        // The variables the context provides cannot be redefined; user functions do not see them.
        let in_function = self
            .return_targets
            .iter()
            .any(|target| matches!(target, ReturnTarget::Function { .. }));
        // The aggregation context covers several scripts with different variables.
        if !in_function
            && self.context != ScriptContext::Aggs
            && global_type(name, self.context).is_some()
        {
            return Err(self.error(span, format!("variable [{name}] is already defined"), name));
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(
                name.to_owned(),
                LocalBinding {
                    meta,
                    captured: false,
                    mutated: false,
                },
            );
        }
        Ok(())
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn prescan_functions(&mut self, statements: &[Stmt]) -> CompileResult<()> {
        for stmt in statements {
            if let Stmt::Function(function) = stmt
                && !self
                    .functions
                    .iter()
                    .any(|sig| sig.name == function.name && sig.arity == function.parameters.len())
            {
                self.register_function(function)?;
            }
        }
        Ok(())
    }

    fn register_function(&mut self, function: &FunctionDecl) -> CompileResult<FunctionSig> {
        let return_meta = self.resolve_type_ref(&function.return_type)?;
        let mut param_tys = Vec::with_capacity(function.parameters.len());
        for parameter in &function.parameters {
            let meta = self.resolve_type_ref(&parameter.param_type)?;
            param_tys.push(meta.ty);
        }
        let sig = FunctionSig {
            name: function.name.clone(),
            arity: function.parameters.len(),
            return_ty: return_meta.ty,
            param_tys,
        };
        if self
            .functions
            .iter()
            .any(|existing| existing.name == sig.name && existing.arity == sig.arity)
        {
            return Err(self.error(
                function.span,
                format!(
                    "function '{}' with {} argument(s) is already defined",
                    sig.name, sig.arity
                ),
                sig.name.clone(),
            ));
        }
        self.functions.push(sig.clone());
        Ok(sig)
    }

    // ---------------------------------------------------------------------
    // Type references
    // ---------------------------------------------------------------------

    fn resolve_type_ref(&mut self, type_ref: &TypeRef) -> CompileResult<ValueMeta> {
        for argument in &type_ref.type_arguments {
            let meta = self.resolve_type_ref(argument)?;
            if matches!(meta.ty, PainlessType::Void) {
                return Err(self.error(
                    type_ref.span,
                    "generic type argument cannot be void",
                    type_ref.name.clone(),
                ));
            }
        }
        let base = match type_ref.name.as_str() {
            "def" => ValueMeta::simple(PainlessType::Def),
            "void" => ValueMeta::simple(PainlessType::Void),
            "boolean" => ValueMeta::simple(PainlessType::Boolean),
            "byte" => ValueMeta::simple(PainlessType::Byte),
            "char" => ValueMeta::simple(PainlessType::Char),
            "short" => ValueMeta::simple(PainlessType::Short),
            "int" => ValueMeta::simple(PainlessType::Int),
            "long" => ValueMeta::simple(PainlessType::Long),
            "float" => ValueMeta::simple(PainlessType::Float),
            "double" => ValueMeta::simple(PainlessType::Double),
            "String" | "java.lang.String" => ValueMeta::simple(PainlessType::String),
            other => {
                let Some(canonical) = canonical_class_name(other) else {
                    return Err(self.error(
                        type_ref.span,
                        format!(
                            "class '{other}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
                        ),
                        other,
                    ));
                };
                let Some(ty) = type_from_class_name(canonical) else {
                    return Err(self.error(
                        type_ref.span,
                        format!(
                            "class '{other}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
                        ),
                        other,
                    ));
                };
                self.extended |= allowlist::ext::is_extended_class(canonical);
                ValueMeta::simple(ty)
            }
        };
        if type_ref.array_dimensions == 0 {
            return Ok(base);
        }
        if matches!(base.ty, PainlessType::Void) {
            return Err(self.error(
                type_ref.span,
                "array element type cannot be void",
                type_ref.name.clone(),
            ));
        }
        let mut array = base;
        for _ in 0..type_ref.array_dimensions {
            array = ValueMeta::array_of(array);
        }
        Ok(array)
    }

    fn meta_assignable(expected: &ValueMeta, actual: &ValueMeta) -> bool {
        if !is_assignable(&expected.ty, &actual.ty) {
            return false;
        }
        if matches!(expected.ty, PainlessType::Array) && matches!(actual.ty, PainlessType::Array) {
            match (&expected.element, &actual.element) {
                (Some(expected_elem), Some(actual_elem)) => {
                    Self::meta_assignable(expected_elem, actual_elem)
                }
                _ => true,
            }
        } else {
            true
        }
    }

    // ---------------------------------------------------------------------
    // Statements
    // ---------------------------------------------------------------------

    fn check_block(&mut self, block: &Block) -> CompileResult<TypedBlock> {
        self.push_scope();
        let mut statements = Vec::with_capacity(block.statements.len());
        for stmt in &block.statements {
            statements.push(self.check_stmt(stmt)?);
        }
        self.pop_scope();
        Ok(TypedBlock {
            statements,
            span: block.span,
        })
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> CompileResult<TypedStmt> {
        match stmt {
            Stmt::Block(block) => Ok(TypedStmt::Block(self.check_block(block)?)),
            Stmt::VarDecl(decl) => self.check_var_decl(decl),
            Stmt::Function(function) => self.check_function(function),
            Stmt::Expr { expr, span } => {
                let checked = self.check_expr(expr)?;
                Ok(TypedStmt::Expr {
                    expr: checked.expr,
                    span: *span,
                })
            }
            Stmt::If { .. } => {
                let mut branches: Vec<(&Expr, &Stmt, Span)> = Vec::new();
                let mut cur = stmt;
                let mut tail_else: Option<&Stmt> = None;
                while let Stmt::If {
                    condition,
                    then_branch,
                    else_branch,
                    span,
                } = cur
                {
                    branches.push((condition, then_branch, *span));
                    if let Some(branch) = else_branch.as_deref() {
                        if matches!(branch, Stmt::If { .. }) {
                            cur = branch;
                            continue;
                        }
                        tail_else = Some(branch);
                    }
                    break;
                }
                let mut checked_branches = Vec::with_capacity(branches.len());
                for (condition, then_branch, span) in branches {
                    let cond = self.check_expr(condition)?;
                    self.require_truthy(&cond.meta.ty, cond.expr.span, "if")?;
                    let then_stmt = Box::new(self.check_stmt(then_branch)?);
                    checked_branches.push((cond.expr, then_stmt, span));
                }
                let mut acc = match tail_else {
                    Some(branch) => Some(Box::new(self.check_stmt(branch)?)),
                    None => None,
                };
                while let Some((condition, then_branch, span)) = checked_branches.pop() {
                    acc = Some(Box::new(TypedStmt::If {
                        condition,
                        then_branch,
                        else_branch: acc,
                        span,
                    }));
                }
                Ok(*acc.expect("non-empty if chain"))
            }
            Stmt::For {
                init,
                condition,
                update,
                body,
                span,
            } => {
                self.push_scope();
                let init = match init {
                    Some(init) => Some(Box::new(self.check_stmt(init)?)),
                    None => None,
                };
                let condition = match condition {
                    Some(condition) => {
                        let checked = self.check_expr(condition)?;
                        self.require_truthy(
                            &checked.meta.ty,
                            checked.expr.span,
                            "for-loop condition",
                        )?;
                        Some(checked.expr)
                    }
                    None => None,
                };
                let mut update_exprs = Vec::with_capacity(update.len());
                for expr in update {
                    update_exprs.push(self.check_expr(expr)?.expr);
                }
                self.loop_depth += 1;
                let body = Box::new(self.check_stmt(body)?);
                self.loop_depth -= 1;
                self.pop_scope();
                Ok(TypedStmt::For {
                    init,
                    condition,
                    update: update_exprs,
                    body,
                    span: *span,
                })
            }
            Stmt::ForEach {
                var_type,
                var_name,
                iterable,
                body,
                span,
            } => {
                let iterable = self.check_expr(iterable)?;
                let iterable_ty = &iterable.meta.ty;
                let valid_iterable = matches!(iterable_ty, PainlessType::Def | PainlessType::Array)
                    || matches!(
                        iterable_ty,
                        PainlessType::Object(name)
                            if matches!(
                                name.as_str(),
                                "List"
                                    | "ArrayList"
                                    | "Set"
                                    | "HashSet"
                                    | "Collection"
                                    | "Map"
                                    | "Stream"
                                    | "Iterator"
                                    | "String"
                                    | "DocValues"
                                    | "Field"
                            ) || allowlist::ext::is_subclass(name, "Iterable")
                    );
                if !valid_iterable {
                    return Err(self.error(
                        iterable.expr.span,
                        format!(
                            "enhanced for-loop requires an iterable value, found '{}'",
                            iterable_ty
                        ),
                        iterable_ty.name(),
                    ));
                }
                let var_meta = match var_type {
                    Some(type_ref) => self.resolve_type_ref(type_ref)?,
                    None => iterable
                        .meta
                        .element
                        .as_deref()
                        .cloned()
                        .unwrap_or_else(|| ValueMeta::simple(PainlessType::Def)),
                };
                self.push_scope();
                self.define_local(var_name, var_meta.clone(), *span)?;
                self.loop_depth += 1;
                let body = Box::new(self.check_stmt(body)?);
                self.loop_depth -= 1;
                self.pop_scope();
                Ok(TypedStmt::ForEach {
                    var_ty: var_meta.ty.clone(),
                    var_unboxed_kind: var_meta.unboxed_kind(),
                    var_name: var_name.clone(),
                    iterable: iterable.expr,
                    body,
                    span: *span,
                })
            }
            Stmt::While {
                condition,
                body,
                span,
            } => {
                if is_true_literal(condition) && is_empty_body(body) {
                    return Err(self.error(*span, "no paths escape from while loop", "while"));
                }
                let condition = self.check_expr(condition)?;
                self.require_truthy(&condition.meta.ty, condition.expr.span, "while")?;
                self.loop_depth += 1;
                let body = Box::new(self.check_stmt(body)?);
                self.loop_depth -= 1;
                Ok(TypedStmt::While {
                    condition: condition.expr,
                    body,
                    span: *span,
                })
            }
            Stmt::DoWhile {
                body,
                condition,
                span,
            } => {
                self.loop_depth += 1;
                let body = Box::new(self.check_stmt(body)?);
                self.loop_depth -= 1;
                let condition = self.check_expr(condition)?;
                self.require_truthy(&condition.meta.ty, condition.expr.span, "do-while")?;
                Ok(TypedStmt::DoWhile {
                    body,
                    condition: condition.expr,
                    span: *span,
                })
            }
            Stmt::Try {
                body,
                catches,
                finally,
                span,
            } => {
                let typed_body = self.check_block(body)?;
                let mut typed_catches = Vec::with_capacity(catches.len());
                for catch in catches {
                    typed_catches.push(self.check_catch(catch)?);
                }
                let typed_finally = match finally {
                    Some(block) => Some(self.check_block(block)?),
                    None => None,
                };
                Ok(TypedStmt::Try {
                    body: typed_body,
                    catches: typed_catches,
                    finally: typed_finally,
                    span: *span,
                })
            }
            Stmt::Return { value, span } => self.check_return(value.as_ref(), *span),
            Stmt::Break { span } => {
                if self.loop_depth == 0 {
                    return Err(self.error(*span, "break statement is not inside a loop", "break"));
                }
                Ok(TypedStmt::Break { span: *span })
            }
            Stmt::Continue { span } => {
                if self.loop_depth == 0 {
                    return Err(self.error(
                        *span,
                        "continue statement is not inside a loop",
                        "continue",
                    ));
                }
                Ok(TypedStmt::Continue { span: *span })
            }
            Stmt::Throw { value, span } => {
                let value = self.check_expr(value)?;
                self.ensure_throwable(&value.meta.ty, value.expr.span)?;
                Ok(TypedStmt::Throw {
                    value: value.expr,
                    span: *span,
                })
            }
            Stmt::Empty { span } => Ok(TypedStmt::Empty { span: *span }),
        }
    }

    fn check_var_decl(&mut self, decl: &VarDecl) -> CompileResult<TypedStmt> {
        let declared_meta = self.resolve_type_ref(&decl.var_type)?;
        let mut declarators = Vec::with_capacity(decl.declarators.len());
        for declarator in &decl.declarators {
            let init = match &declarator.init {
                Some(init) => {
                    let checked = self.check_expr(init)?;
                    if declared_meta.ty == PainlessType::Def && self.holds_object(&checked) {
                        self.object_locals.insert(declarator.name.clone());
                    }
                    let literal_fits = int_literal_fits(init, &declared_meta.ty);
                    if !Self::meta_assignable(&declared_meta, &checked.meta) && !literal_fits {
                        return Err(self.error(
                            declarator.span,
                            format!(
                                "cannot assign value of type '{}' to variable '{}' of type '{}'",
                                checked.meta.ty, declarator.name, declared_meta.ty
                            ),
                            declarator.name.clone(),
                        ));
                    }
                    Some(checked.expr)
                }
                None => None,
            };
            self.define_local(&declarator.name, declared_meta.clone(), declarator.span)?;
            declarators.push(TypedVarDeclarator {
                name: declarator.name.clone(),
                ty: declared_meta.ty.clone(),
                unboxed_kind: declared_meta.unboxed_kind(),
                init,
                span: declarator.span,
            });
        }
        Ok(TypedStmt::VarDecl(TypedVarDecl {
            ty: declared_meta.ty,
            declarators,
            span: decl.span,
        }))
    }

    fn check_function(&mut self, function: &FunctionDecl) -> CompileResult<TypedStmt> {
        let sig = if let Some(sig) = self
            .functions
            .iter()
            .find(|sig| sig.name == function.name && sig.arity == function.parameters.len())
            .cloned()
        {
            sig
        } else {
            self.register_function(function)?
        };
        let mut parameters = Vec::with_capacity(function.parameters.len());
        let mut param_metas = Vec::with_capacity(function.parameters.len());
        for parameter in &function.parameters {
            let meta = self.resolve_type_ref(&parameter.param_type)?;
            parameters.push(TypedParameter {
                name: parameter.name.clone(),
                ty: meta.ty.clone(),
                unboxed_kind: meta.unboxed_kind(),
                span: parameter.span,
            });
            param_metas.push((parameter.name.clone(), meta, parameter.span));
        }
        let saved_scopes = std::mem::take(&mut self.scopes);
        self.scopes.push(HashMap::new());
        self.return_targets.push(ReturnTarget::Function {
            name: sig.name.clone(),
            return_ty: sig.return_ty.clone(),
        });
        let body_result = param_metas
            .into_iter()
            .try_for_each(|(name, meta, span)| self.define_local(&name, meta, span))
            .and_then(|()| self.check_block(&function.body));
        self.return_targets.pop();
        self.scopes = saved_scopes;
        let body = body_result?;
        Ok(TypedStmt::Function(TypedFunctionDecl {
            return_ty: sig.return_ty,
            name: function.name.clone(),
            parameters,
            body,
            is_static: function.is_static,
            span: function.span,
        }))
    }

    fn check_catch(&mut self, catch: &CatchClause) -> CompileResult<TypedCatchClause> {
        let mut resolved_types = Vec::with_capacity(catch.exception_types.len());
        let mut first_ty: Option<PainlessType> = None;
        for type_ref in &catch.exception_types {
            let meta = self.resolve_type_ref(type_ref)?;
            if !is_exception_type(&meta.ty) {
                return Err(self.error(
                    type_ref.span,
                    format!("catch type '{}' is not an allowed exception type", meta.ty),
                    meta.ty.name(),
                ));
            }
            if first_ty.is_none() {
                first_ty = Some(meta.ty);
            }
            resolved_types.push(type_ref.clone());
        }
        let catch_ty = if catch.exception_types.len() == 1 {
            first_ty.unwrap_or(PainlessType::Object("Exception".to_owned()))
        } else {
            PainlessType::Object("Exception".to_owned())
        };
        self.push_scope();
        self.define_local(&catch.name, ValueMeta::simple(catch_ty.clone()), catch.span)?;
        let body_result = self.check_block(&catch.body);
        self.pop_scope();
        let body = body_result?;
        Ok(TypedCatchClause {
            ty: catch_ty,
            exception_types: resolved_types,
            name: catch.name.clone(),
            body,
            span: catch.span,
        })
    }

    fn check_return(&mut self, value: Option<&Expr>, span: Span) -> CompileResult<TypedStmt> {
        let checked = match value {
            Some(value) => Some(self.check_expr(value)?),
            None => None,
        };
        let has_value = checked.is_some();
        let ty = checked
            .as_ref()
            .map_or(PainlessType::Void, |checked| checked.meta.ty.clone());
        let target = self
            .return_targets
            .last()
            .cloned()
            .unwrap_or(ReturnTarget::Script(self.context));
        match target {
            ReturnTarget::Script(context) => {
                if context != self.context {
                    return Err(self.error(
                        span,
                        "internal context mismatch while validating return",
                        ty.name(),
                    ));
                }
                self.validate_script_return(&ty, span, has_value)?;
                self.has_top_level_return = true;
                self.top_level_return_type = Some(ty.clone());
            }
            ReturnTarget::Function { name, return_ty } => {
                if matches!(return_ty, PainlessType::Void) {
                    if has_value && !matches!(ty, PainlessType::Void) {
                        return Err(self.error(
                            span,
                            format!("void function '{name}' cannot return a value of type '{ty}'"),
                            ty.name(),
                        ));
                    }
                } else if !has_value {
                    return Err(self.error(
                        span,
                        format!("function '{name}' must return a value of type '{return_ty}'"),
                        return_ty.name(),
                    ));
                } else if !is_assignable(&return_ty, &ty) {
                    return Err(self.error(
                        span,
                        format!(
                            "function '{name}' return type '{ty}' is not assignable to declared return type '{return_ty}'"
                        ),
                        ty.name(),
                    ));
                }
            }
            ReturnTarget::Lambda => {}
        }
        Ok(TypedStmt::Return {
            value: checked.map(|checked| checked.expr),
            ty,
            span,
        })
    }

    fn validate_script_return(
        &self,
        ty: &PainlessType,
        span: Span,
        has_value: bool,
    ) -> CompileResult<()> {
        match self.context.return_constraint() {
            ReturnConstraint::Any => Ok(()),
            ReturnConstraint::Void => {
                if has_value && !matches!(ty, PainlessType::Void) {
                    return Err(self.error(
                        span,
                        format!(
                            "context '{}' expects a void script and rejects return type '{ty}'",
                            self.context
                        ),
                        ty.name(),
                    ));
                }
                Ok(())
            }
            ReturnConstraint::Numeric => {
                if !has_value {
                    return Err(self.error(
                        span,
                        format!(
                            "context '{}' requires a numeric return value, but return has no value",
                            self.context
                        ),
                        "return",
                    ));
                }
                if ty.is_numeric() || matches!(ty, PainlessType::Def) {
                    Ok(())
                } else {
                    Err(self.error(
                        span,
                        format!(
                            "return type '{ty}' is not valid for context '{}' (expected a numeric value)",
                            self.context
                        ),
                        ty.name(),
                    ))
                }
            }
            ReturnConstraint::Boolean => {
                if !has_value {
                    return Err(self.error(
                        span,
                        format!(
                            "context '{}' requires a boolean return value, but return has no value",
                            self.context
                        ),
                        "return",
                    ));
                }
                if matches!(ty, PainlessType::Boolean | PainlessType::Def) {
                    Ok(())
                } else {
                    Err(self.error(
                        span,
                        format!(
                            "return type '{ty}' is not valid for context '{}' (expected a boolean value)",
                            self.context
                        ),
                        ty.name(),
                    ))
                }
            }
        }
    }

    fn require_truthy(&self, ty: &PainlessType, span: Span, construct: &str) -> CompileResult<()> {
        if matches!(ty, PainlessType::Boolean | PainlessType::Def) {
            Ok(())
        } else {
            Err(self.error(
                span,
                format!("{construct} condition must be boolean, found '{ty}'"),
                ty.name(),
            ))
        }
    }

    fn ensure_throwable(&self, ty: &PainlessType, span: Span) -> CompileResult<()> {
        let allowed = matches!(ty, PainlessType::Def | PainlessType::Null) || is_exception_type(ty);
        if allowed {
            Ok(())
        } else {
            Err(self.error(
                span,
                format!("thrown value of type '{ty}' is not an allowed exception"),
                ty.name(),
            ))
        }
    }

    // ---------------------------------------------------------------------
    // Expressions
    // ---------------------------------------------------------------------

    fn check_expr(&mut self, expr: &Expr) -> CompileResult<ExprResult> {
        match expr {
            Expr::Literal { value, span } => {
                let ty = match value {
                    Literal::Int(_) => PainlessType::Int,
                    Literal::Long(_) => PainlessType::Long,
                    Literal::Float(_) => PainlessType::Float,
                    Literal::Double(_) => PainlessType::Double,
                    Literal::String(_) => PainlessType::String,
                    Literal::Bool(_) => PainlessType::Boolean,
                    Literal::Null => PainlessType::Null,
                    Literal::Regex(_) => PainlessType::Object("Pattern".to_owned()),
                };
                Ok(ExprResult::new(
                    TypedExprKind::Literal(value.clone()),
                    ValueMeta::simple(ty),
                    *span,
                ))
            }
            Expr::Ident { name, span } => {
                self.check_ident(name, *span, TypedExprKind::Ident { name: name.clone() })
            }
            Expr::This { span } => Ok(ExprResult::new(
                TypedExprKind::This,
                ValueMeta::simple(PainlessType::Object("Script".to_owned())),
                *span,
            )),
            Expr::Super { span } => {
                Err(self.error(*span, "super is not allowed in Painless scripts", "super"))
            }
            Expr::ListLiteral { elements, span } => {
                let mut typed = Vec::with_capacity(elements.len());
                for element in elements {
                    let checked = self.check_expr(element)?;
                    if matches!(checked.meta.ty, PainlessType::Void) {
                        return Err(self.error(
                            checked.expr.span,
                            "list literal element cannot be void",
                            "void",
                        ));
                    }
                    self.keep(&checked);
                    typed.push(checked.expr);
                }
                Ok(ExprResult::new(
                    TypedExprKind::ListLiteral { elements: typed },
                    ValueMeta::simple(PainlessType::Object("List".to_owned())),
                    *span,
                ))
            }
            Expr::MapLiteral { entries, span } => {
                let mut typed = Vec::with_capacity(entries.len());
                for entry in entries {
                    typed.push(self.check_map_entry(entry)?);
                }
                Ok(ExprResult::new(
                    TypedExprKind::MapLiteral { entries: typed },
                    ValueMeta::simple(PainlessType::Object("Map".to_owned())),
                    *span,
                ))
            }
            Expr::Unary { op, operand, span } => self.check_unary(*op, operand, *span),
            Expr::Postfix { op, operand, span } => self.check_postfix(*op, operand, *span),
            Expr::Binary { .. } => {
                // Walk left-leaning binary chains iteratively so long `a + b + c + ...` expressions
                // stay off the Rust call stack during type checking.
                let mut steps: Vec<(BinaryOp, &Expr, Span)> = Vec::new();
                let mut cur = expr;
                while let Expr::Binary {
                    op,
                    left,
                    right,
                    span,
                } = cur
                {
                    steps.push((*op, right.as_ref(), *span));
                    cur = left.as_ref();
                }
                let mut acc = self.check_expr(cur)?;
                while let Some((op, right, span)) = steps.pop() {
                    let right_checked = self.check_expr(right)?;
                    let meta = self.binary_result_type(op, &acc.meta, &right_checked.meta, span)?;
                    acc = ExprResult::new(
                        TypedExprKind::Binary {
                            op,
                            left: Box::new(acc.expr),
                            right: Box::new(right_checked.expr),
                        },
                        meta,
                        span,
                    );
                }
                Ok(acc)
            }
            Expr::Assignment {
                op,
                target,
                value,
                span,
            } => self.check_assignment(*op, target, value, *span),
            Expr::Ternary { .. } => {
                let mut steps: Vec<(&Expr, &Expr, Span)> = Vec::new();
                let mut cur = expr;
                while let Expr::Ternary {
                    condition,
                    then_expr,
                    else_expr,
                    span,
                } = cur
                {
                    steps.push((condition.as_ref(), then_expr.as_ref(), *span));
                    cur = else_expr.as_ref();
                }
                let mut acc = self.check_expr(cur)?;
                while let Some((condition, then_expr, span)) = steps.pop() {
                    let cond_checked = self.check_expr(condition)?;
                    self.require_truthy(&cond_checked.meta.ty, cond_checked.expr.span, "ternary")?;
                    let then_checked = self.check_expr(then_expr)?;
                    let common = common_type(&then_checked.meta.ty, &acc.meta.ty);
                    acc = ExprResult::new(
                        TypedExprKind::Ternary {
                            condition: Box::new(cond_checked.expr),
                            then_expr: Box::new(then_checked.expr),
                            else_expr: Box::new(acc.expr),
                        },
                        ValueMeta::simple(common),
                        span,
                    );
                }
                Ok(acc)
            }
            Expr::Elvis { left, right, span } => {
                let left = self.check_expr(left)?;
                let right = self.check_expr(right)?;
                let common = common_type(&left.meta.ty, &right.meta.ty);
                Ok(ExprResult::new(
                    TypedExprKind::Elvis {
                        left: Box::new(left.expr),
                        right: Box::new(right.expr),
                    },
                    ValueMeta::simple(common),
                    *span,
                ))
            }
            Expr::Cast {
                type_ref,
                expr,
                span,
            } => {
                let target = self.resolve_type_ref(type_ref)?;
                let mut checked = self.check_expr(expr)?;
                // A one-character string constant casts to `char` at compile time.
                if target.ty == PainlessType::Char {
                    checked = char_constant(checked);
                }
                if !is_castable(&target.ty, &checked.meta.ty) {
                    return Err(self.error(
                        *span,
                        format!(
                            "cannot cast value of type '{}' to '{}'",
                            checked.meta.ty, target.ty
                        ),
                        target.ty.name(),
                    ));
                }
                Ok(ExprResult::new(
                    TypedExprKind::Cast {
                        type_ref: type_ref.clone(),
                        target_type: target.ty.clone(),
                        expr: Box::new(checked.expr),
                    },
                    target,
                    *span,
                ))
            }
            Expr::InstanceOf {
                expr,
                type_ref,
                span,
            } => {
                let target = self.resolve_type_ref(type_ref)?;
                if matches!(
                    target.ty,
                    PainlessType::Void | PainlessType::Def | PainlessType::Null
                ) || target.ty.is_primitive()
                {
                    return Err(self.error(
                        *span,
                        format!(
                            "instanceof requires a reference type, found '{}'",
                            target.ty
                        ),
                        target.ty.name(),
                    ));
                }
                let checked = self.check_expr(expr)?;
                Ok(ExprResult::new(
                    TypedExprKind::InstanceOf {
                        expr: Box::new(checked.expr),
                        type_ref: type_ref.clone(),
                        target_type: target.ty,
                    },
                    ValueMeta::simple(PainlessType::Boolean),
                    *span,
                ))
            }
            Expr::Call { .. } | Expr::Member { .. } | Expr::Index { .. } => {
                self.check_postfix_chain(expr)
            }
            Expr::MethodRef {
                receiver,
                method,
                span,
            } => self.check_method_ref(receiver, method, *span),
            Expr::Lambda {
                parameters,
                body,
                span,
            } => self.check_lambda(parameters, body, *span),
            Expr::NewObject {
                type_ref,
                arguments,
                span,
            } => self.check_new_object(type_ref, arguments, *span),
            Expr::NewArray {
                element_type,
                size,
                more_sizes,
                initializer,
                span,
            } if more_sizes.is_empty() => {
                self.check_new_array(element_type, size.as_deref(), initializer.as_deref(), *span)
            }
            Expr::NewArray {
                element_type,
                size,
                more_sizes,
                span,
                ..
            } => self.check_array_of_arrays(
                element_type,
                size.iter().map(|size| &**size).chain(more_sizes),
                *span,
            ),
        }
    }

    fn check_ident(
        &mut self,
        name: &str,
        span: Span,
        kind: TypedExprKind,
    ) -> CompileResult<ExprResult> {
        let found = self
            .scopes
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, scope)| scope.get(name).map(|b| (idx, b.meta.clone(), b.mutated)));
        if let Some((def_scope_idx, meta, mutated)) = found {
            if let Some(inner_lambda) = self.lambda_scopes.last()
                && def_scope_idx < inner_lambda.scope_depth
            {
                if mutated {
                    return Err(self.error(
                        span,
                        format!(
                            "variable [{name}] used in lambda expression should be final or effectively final"
                        ),
                        name,
                    ));
                }
                if let Some(binding) = self
                    .scopes
                    .get_mut(def_scope_idx)
                    .and_then(|s| s.get_mut(name))
                {
                    binding.captured = true;
                }
                for lscope in &mut self.lambda_scopes {
                    if def_scope_idx < lscope.scope_depth
                        && !lscope.captures.iter().any(|c| c == name)
                    {
                        lscope.captures.push(name.to_owned());
                    }
                }
            }
            return Ok(ExprResult::new(kind, meta, span));
        }
        if let Some(contexts) = ScriptContext::global_contexts(name) {
            if let Some(ty) = global_type(name, self.context) {
                return Ok(ExprResult::new(kind, ValueMeta::simple(ty), span));
            }
            let allowed = contexts
                .iter()
                .map(|context| context.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(self.error(
                span,
                format!(
                    "global '{name}' is not available in context '{}'; it is only allowed in: {allowed}",
                    self.context
                ),
                name,
            ));
        }
        if let Some(canonical) = canonical_class_name(name)
            && let Some(ty) = type_from_class_name(canonical)
        {
            self.extended |= allowlist::ext::is_extended_class(canonical);
            return Ok(ExprResult::new(kind, ValueMeta::simple(ty), span));
        }
        if name.chars().next().is_some_and(char::is_uppercase) {
            return Err(self.error(
                span,
                format!(
                    "class '{name}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
                ),
                name,
            ));
        }
        Err(self.error(span, format!("unknown variable '{name}'"), name))
    }

    fn check_map_entry(&mut self, entry: &MapEntry) -> CompileResult<TypedMapEntry> {
        let key = self.check_expr(&entry.key)?;
        let value = self.check_expr(&entry.value)?;
        if matches!(value.meta.ty, PainlessType::Void) {
            return Err(self.error(entry.span, "map literal value cannot be void", "void"));
        }
        self.keep(&key);
        self.keep(&value);
        Ok(TypedMapEntry {
            key: key.expr,
            value: value.expr,
            span: entry.span,
        })
    }

    fn check_unary(
        &mut self,
        op: UnaryOp,
        operand: &Expr,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let checked = self.check_expr(operand)?;
        let result_ty = match op {
            UnaryOp::Not => {
                if !matches!(checked.meta.ty, PainlessType::Boolean | PainlessType::Def) {
                    return Err(self.error(
                        span,
                        format!(
                            "operator '!' requires a boolean operand, found '{}'",
                            checked.meta.ty
                        ),
                        checked.meta.ty.name(),
                    ));
                }
                PainlessType::Boolean
            }
            UnaryOp::BitNot => {
                if !matches!(checked.meta.ty, PainlessType::Def) && !checked.meta.ty.is_integral() {
                    return Err(self.error(
                        span,
                        format!(
                            "operator '~' requires an integral operand, found '{}'",
                            checked.meta.ty
                        ),
                        checked.meta.ty.name(),
                    ));
                }
                if matches!(checked.meta.ty, PainlessType::Def) {
                    PainlessType::Def
                } else if matches!(checked.meta.ty, PainlessType::Long) {
                    PainlessType::Long
                } else {
                    PainlessType::Int
                }
            }
            UnaryOp::Neg | UnaryOp::Pos => {
                if !matches!(checked.meta.ty, PainlessType::Def) && !checked.meta.ty.is_numeric() {
                    return Err(self.error(
                        span,
                        format!(
                            "unary operator requires a numeric operand, found '{}'",
                            checked.meta.ty
                        ),
                        checked.meta.ty.name(),
                    ));
                }
                unary_numeric_promotion(&checked.meta.ty)
            }
            UnaryOp::PreIncrement | UnaryOp::PreDecrement => {
                self.ensure_writable_lvalue(operand, &checked, span)?;
                self.ensure_numeric_mutation(&checked.meta.ty, span)?;
                checked.meta.ty.clone()
            }
        };
        Ok(ExprResult::new(
            TypedExprKind::Unary {
                op,
                operand: Box::new(checked.expr),
            },
            ValueMeta::simple(result_ty),
            span,
        ))
    }

    fn check_postfix(
        &mut self,
        op: PostfixOp,
        operand: &Expr,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let checked = self.check_expr(operand)?;
        self.ensure_writable_lvalue(operand, &checked, span)?;
        self.ensure_numeric_mutation(&checked.meta.ty, span)?;
        let ty = checked.meta.ty.clone();
        Ok(ExprResult::new(
            TypedExprKind::Postfix {
                op,
                operand: Box::new(checked.expr),
            },
            ValueMeta::simple(ty),
            span,
        ))
    }

    fn ensure_numeric_mutation(&self, ty: &PainlessType, span: Span) -> CompileResult<()> {
        if matches!(ty, PainlessType::Def) || ty.is_numeric() {
            Ok(())
        } else {
            Err(self.error(
                span,
                format!("increment/decrement requires a numeric operand, found '{ty}'"),
                ty.name(),
            ))
        }
    }

    fn binary_result_type(
        &self,
        op: BinaryOp,
        left: &ValueMeta,
        right: &ValueMeta,
        span: Span,
    ) -> CompileResult<ValueMeta> {
        let l = &left.ty;
        let r = &right.ty;
        let result = match op {
            BinaryOp::Add => {
                if matches!(l, PainlessType::String) || matches!(r, PainlessType::String) {
                    PainlessType::String
                } else if matches!(l, PainlessType::Def) || matches!(r, PainlessType::Def) {
                    let other = if matches!(l, PainlessType::Def) { r } else { l };
                    if matches!(other, PainlessType::Def) || other.is_numeric() {
                        PainlessType::Def
                    } else {
                        return Err(self.binary_type_error(op, l, r, span));
                    }
                } else if l.is_numeric() && r.is_numeric() {
                    binary_numeric_promotion(l, r)
                } else {
                    return Err(self.binary_type_error(op, l, r, span));
                }
            }
            BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => {
                if matches!(l, PainlessType::Def) || matches!(r, PainlessType::Def) {
                    let other = if matches!(l, PainlessType::Def) { r } else { l };
                    if matches!(other, PainlessType::Def) || other.is_numeric() {
                        PainlessType::Def
                    } else {
                        return Err(self.binary_type_error(op, l, r, span));
                    }
                } else if l.is_numeric() && r.is_numeric() {
                    binary_numeric_promotion(l, r)
                } else {
                    return Err(self.binary_type_error(op, l, r, span));
                }
            }
            BinaryOp::Eq | BinaryOp::NotEq => {
                if matches!(l, PainlessType::Void) || matches!(r, PainlessType::Void) {
                    return Err(self.binary_type_error(op, l, r, span));
                }
                PainlessType::Boolean
            }
            BinaryOp::RefEq | BinaryOp::RefNotEq => {
                let reference_like = |ty: &PainlessType| {
                    matches!(ty, PainlessType::Def | PainlessType::Null) || ty.is_reference()
                };
                if !reference_like(l) || !reference_like(r) {
                    return Err(self.error(
                        span,
                        format!(
                            "reference equality operator {op:?} requires reference operands, found '{l}' and '{r}'"
                        ),
                        l.name(),
                    ));
                }
                PainlessType::Boolean
            }
            BinaryOp::Match | BinaryOp::FullMatch => {
                let left_ok = matches!(
                    l,
                    PainlessType::String | PainlessType::Def | PainlessType::Object(_)
                ) && !matches!(l, PainlessType::Object(name) if name != "StringBuilder" && name != "CharSequence");
                let right_ok = matches!(r, PainlessType::Def | PainlessType::Object(_))
                    && !matches!(r, PainlessType::Object(name) if name != "Pattern");
                if !left_ok {
                    return Err(self.error(
                        span,
                        format!("regex operator requires a string-like left operand, found '{l}'"),
                        l.name(),
                    ));
                }
                if !right_ok {
                    return Err(self.error(
                        span,
                        format!(
                            "regex operator requires a Pattern literal or variable on the right, found '{r}'"
                        ),
                        r.name(),
                    ));
                }
                PainlessType::Boolean
            }
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                if matches!(l, PainlessType::Def) || matches!(r, PainlessType::Def) {
                    let other = if matches!(l, PainlessType::Def) { r } else { l };
                    if !matches!(other, PainlessType::Def) && !other.is_numeric() {
                        return Err(self.binary_type_error(op, l, r, span));
                    }
                } else if !(l.is_numeric() && r.is_numeric()) {
                    return Err(self.binary_type_error(op, l, r, span));
                }
                PainlessType::Boolean
            }
            BinaryOp::And | BinaryOp::Or => {
                for ty in [l, r] {
                    if !matches!(ty, PainlessType::Boolean | PainlessType::Def) {
                        return Err(self.error(
                            span,
                            format!("logical operator requires boolean operands, found '{ty}'"),
                            ty.name(),
                        ));
                    }
                }
                PainlessType::Boolean
            }
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                if matches!(l, PainlessType::Boolean) && matches!(r, PainlessType::Boolean) {
                    PainlessType::Boolean
                } else if matches!(l, PainlessType::Def) || matches!(r, PainlessType::Def) {
                    let other = if matches!(l, PainlessType::Def) { r } else { l };
                    if matches!(other, PainlessType::Def)
                        || other.is_integral()
                        || matches!(other, PainlessType::Boolean)
                    {
                        PainlessType::Def
                    } else {
                        return Err(self.binary_type_error(op, l, r, span));
                    }
                } else if l.is_integral() && r.is_integral() {
                    binary_numeric_promotion(l, r)
                } else {
                    return Err(self.binary_type_error(op, l, r, span));
                }
            }
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::UShr => {
                if !matches!(l, PainlessType::Def) && !l.is_integral() {
                    return Err(self.binary_type_error(op, l, r, span));
                }
                if !matches!(r, PainlessType::Def) && !r.is_integral() {
                    return Err(self.error(
                        span,
                        format!("shift distance must be integral, found '{r}'"),
                        r.name(),
                    ));
                }
                if matches!(l, PainlessType::Def) {
                    PainlessType::Def
                } else if matches!(l, PainlessType::Long) {
                    PainlessType::Long
                } else {
                    PainlessType::Int
                }
            }
        };
        Ok(ValueMeta::simple(result))
    }

    fn binary_type_error(
        &self,
        op: BinaryOp,
        left: &PainlessType,
        right: &PainlessType,
        span: Span,
    ) -> CompileError {
        self.error(
            span,
            format!("operator {op:?} cannot be applied to types '{left}' and '{right}'"),
            left.name(),
        )
    }

    fn check_assignment(
        &mut self,
        op: AssignOp,
        target: &Expr,
        value: &Expr,
        span: Span,
    ) -> CompileResult<ExprResult> {
        if let Some(root) = root_ident(target)
            && root == "doc"
        {
            return Err(self.error(
                target.span(),
                format!("'{root}' is read-only and cannot be assigned to"),
                root,
            ));
        }
        let target_checked = self.check_expr(target)?;
        self.ensure_writable_lvalue(target, &target_checked, span)?;
        let value_checked = self.check_expr(value)?;
        match target {
            Expr::Ident { name, .. } => {
                if self.holds_object(&value_checked) {
                    self.object_locals.insert(name.clone());
                }
            }
            _ => self.keep(&value_checked),
        }
        let result_ty = if matches!(op, AssignOp::Assign) {
            let literal_fits = int_literal_fits(value, &target_checked.meta.ty);
            if !Self::meta_assignable(&target_checked.meta, &value_checked.meta) && !literal_fits {
                return Err(self.error(
                    span,
                    format!(
                        "cannot assign value of type '{}' to target of type '{}'",
                        value_checked.meta.ty, target_checked.meta.ty
                    ),
                    value_checked.meta.ty.name(),
                ));
            }
            target_checked.meta.ty.clone()
        } else {
            let binary_op = match op {
                AssignOp::AddAssign => BinaryOp::Add,
                AssignOp::SubAssign => BinaryOp::Sub,
                AssignOp::MulAssign => BinaryOp::Mul,
                AssignOp::DivAssign => BinaryOp::Div,
                AssignOp::ModAssign => BinaryOp::Mod,
                AssignOp::BitAndAssign => BinaryOp::BitAnd,
                AssignOp::BitOrAssign => BinaryOp::BitOr,
                AssignOp::BitXorAssign => BinaryOp::BitXor,
                AssignOp::ShlAssign => BinaryOp::Shl,
                AssignOp::ShrAssign => BinaryOp::Shr,
                AssignOp::UShrAssign => BinaryOp::UShr,
                AssignOp::Assign => unreachable!(),
            };
            let computed = self.binary_result_type(
                binary_op,
                &target_checked.meta,
                &value_checked.meta,
                span,
            )?;
            if !compound_assignable(&target_checked.meta.ty, &computed.ty) {
                return Err(self.error(
                    span,
                    format!(
                        "compound assignment of '{}' to target of type '{}' is not allowed",
                        computed.ty, target_checked.meta.ty
                    ),
                    computed.ty.name(),
                ));
            }
            target_checked.meta.ty.clone()
        };
        Ok(ExprResult::new(
            TypedExprKind::Assignment {
                op,
                target: Box::new(target_checked.expr),
                value: Box::new(value_checked.expr),
            },
            ValueMeta::simple(result_ty),
            span,
        ))
    }

    fn ensure_writable_lvalue(
        &mut self,
        ast: &Expr,
        typed: &ExprResult,
        span: Span,
    ) -> CompileResult<()> {
        match &typed.expr.kind {
            TypedExprKind::Ident { name } => {
                let found = self
                    .scopes
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(idx, scope)| scope.get(name).map(|b| (idx, b.captured)));
                if let Some((def_scope_idx, captured)) = found {
                    if captured {
                        return Err(self.error(
                            span,
                            format!(
                                "variable [{name}] used in lambda expression should be final or effectively final"
                            ),
                            name.clone(),
                        ));
                    }
                    if let Some(inner_lambda) = self.lambda_scopes.last()
                        && def_scope_idx < inner_lambda.scope_depth
                    {
                        return Err(self.error(
                            span,
                            format!(
                                "variable [{name}] used in lambda expression should be final or effectively final"
                            ),
                            name.clone(),
                        ));
                    }
                    if let Some(binding) = self
                        .scopes
                        .get_mut(def_scope_idx)
                        .and_then(|s| s.get_mut(name))
                    {
                        binding.mutated = true;
                    }
                    Ok(())
                } else {
                    Err(self.error(
                        span,
                        format!("cannot assign to non-variable '{name}'"),
                        name.clone(),
                    ))
                }
            }
            TypedExprKind::Member {
                object,
                property,
                null_safe,
            } => {
                let _ = ast;
                if *null_safe {
                    return Err(self.error(
                        span,
                        "cannot assign through null-safe member access",
                        property.clone(),
                    ));
                }
                if property == "class" {
                    return Err(self.error(
                        span,
                        "field 'class' is not allowed by the OpenSearch 3.10.1 Painless allowlist",
                        property.clone(),
                    ));
                }
                if matches!(object.ty, PainlessType::Def) {
                    return Ok(());
                }
                let field = resolve_field(&object.ty, property)
                    .map_err(|err| self.map_allowlist_error(span, property, err))?;
                if !field.writable {
                    return Err(self.error(
                        span,
                        format!("field '{property}' on '{}' is read-only", field.owner),
                        property.clone(),
                    ));
                }
                Ok(())
            }
            TypedExprKind::Index { object, .. } => match &object.ty {
                PainlessType::Def | PainlessType::Array => Ok(()),
                PainlessType::Object(name)
                    if matches!(name.as_str(), "List" | "ArrayList" | "Map" | "HashMap") =>
                {
                    Ok(())
                }
                other => Err(self.error(
                    span,
                    format!("cannot assign to an index of type '{other}'"),
                    other.name(),
                )),
            },
            _ => Err(self.error(span, "invalid assignment target", "assignment target")),
        }
    }

    fn check_postfix_chain(&mut self, expr: &Expr) -> CompileResult<ExprResult> {
        enum PostfixStep<'a> {
            Call {
                raw_object: &'a Expr,
                callee_span: Span,
                property: &'a str,
                member_null_safe: bool,
                arguments: &'a [Expr],
                null_safe: bool,
                span: Span,
            },
            Member {
                raw_object: &'a Expr,
                property: &'a str,
                null_safe: bool,
                span: Span,
            },
            Index {
                index: &'a Expr,
                null_safe: bool,
                span: Span,
            },
        }
        let mut steps: Vec<PostfixStep<'_>> = Vec::new();
        let mut cur = expr;
        loop {
            match cur {
                Expr::Call {
                    callee,
                    arguments,
                    null_safe,
                    span,
                } => match callee.as_ref() {
                    Expr::Member {
                        object,
                        property,
                        null_safe: member_null_safe,
                        span: callee_span,
                    } if !matches!(object.as_ref(), Expr::This { .. })
                        && self.class_path(object).is_none() =>
                    {
                        steps.push(PostfixStep::Call {
                            raw_object: object.as_ref(),
                            callee_span: *callee_span,
                            property: property.as_str(),
                            member_null_safe: *member_null_safe,
                            arguments: arguments.as_slice(),
                            null_safe: *null_safe,
                            span: *span,
                        });
                        cur = object.as_ref();
                    }
                    _ => break,
                },
                Expr::Member {
                    object,
                    property,
                    null_safe,
                    span,
                } if self.class_path(object).is_none() && qualified_path(object).is_none() => {
                    steps.push(PostfixStep::Member {
                        raw_object: object.as_ref(),
                        property: property.as_str(),
                        null_safe: *null_safe,
                        span: *span,
                    });
                    cur = object.as_ref();
                }
                Expr::Index {
                    object,
                    index,
                    null_safe,
                    span,
                } => {
                    steps.push(PostfixStep::Index {
                        index: index.as_ref(),
                        null_safe: *null_safe,
                        span: *span,
                    });
                    cur = object.as_ref();
                }
                _ => break,
            }
        }
        if steps.is_empty() {
            return match cur {
                Expr::Call {
                    callee,
                    arguments,
                    null_safe,
                    span,
                } => self.check_call(callee, arguments, *null_safe, *span),
                Expr::Member {
                    object,
                    property,
                    null_safe,
                    span,
                } => self.check_member(object, property, *null_safe, *span),
                Expr::Index {
                    object,
                    index,
                    null_safe,
                    span,
                } => self.check_index(object, index, *null_safe, *span),
                _ => unreachable!(),
            };
        }
        let mut acc = self.check_expr(cur)?;
        while let Some(step) = steps.pop() {
            acc = match step {
                PostfixStep::Call {
                    raw_object,
                    callee_span,
                    property,
                    member_null_safe,
                    arguments,
                    null_safe,
                    span,
                } => self.check_member_call_on(
                    raw_object,
                    acc,
                    callee_span,
                    property,
                    member_null_safe,
                    arguments,
                    null_safe,
                    span,
                )?,
                PostfixStep::Member {
                    raw_object,
                    property,
                    null_safe,
                    span,
                } => self.check_member_on(raw_object, acc, property, null_safe, span)?,
                PostfixStep::Index {
                    index,
                    null_safe,
                    span,
                } => self.check_index_on(acc, index, null_safe, span)?,
            };
        }
        Ok(acc)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_member_call_on(
        &mut self,
        _raw_object: &Expr,
        object_checked: ExprResult,
        callee_span: Span,
        property: &str,
        member_null_safe: bool,
        arguments: &[Expr],
        null_safe: bool,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let mut typed_args = Vec::with_capacity(arguments.len());
        let mut arg_types = Vec::with_capacity(arguments.len());
        for argument in arguments {
            let checked = self.check_expr(argument)?;
            if matches!(checked.meta.ty, PainlessType::Void) {
                return Err(self.error(checked.expr.span, "call argument cannot be void", "void"));
            }
            if keeps_arguments(&object_checked.meta.ty) {
                self.keep(&checked);
            }
            arg_types.push(checked.meta.ty.clone());
            typed_args.push(checked.expr);
        }
        if property == "getClass" {
            return Err(self.error(
                span,
                format!(
                    "method 'getClass' with {} argument(s) is not allowed on '{}' by the OpenSearch 3.10.1 Painless allowlist (reflection is disabled)",
                    arguments.len(),
                    object_checked.meta.ty
                ),
                "getClass",
            ));
        }
        if matches!(object_checked.meta.ty, PainlessType::Null) {
            if member_null_safe || null_safe {
                return Ok(ExprResult::new(
                    TypedExprKind::Call {
                        callee: Box::new(TypedExpr::new(
                            TypedExprKind::Member {
                                object: Box::new(object_checked.expr),
                                property: property.to_owned(),
                                null_safe: member_null_safe,
                            },
                            PainlessType::Function,
                            callee_span,
                        )),
                        arguments: typed_args,
                        resolved: None,
                        null_safe,
                    },
                    ValueMeta::simple(PainlessType::Null),
                    span,
                ));
            }
            return Err(self.error(
                span,
                format!("cannot invoke method '{property}' on null"),
                property,
            ));
        }
        let of_doc_values = matches!(
            &object_checked.meta.ty,
            PainlessType::Object(name) if name == "DocValues"
        );
        let found = match resolve_method(
            &object_checked.meta.ty,
            property,
            arguments.len(),
            &arg_types,
        ) {
            Err(AllowlistError::MethodNotAllowed { .. }) if of_doc_values => {
                Ok(method_of_values(property, &arg_types))
            }
            found => found,
        };
        let mut resolved = found.map_err(|err| {
            let mut message = err.to_string();
            if matches!(err, AllowlistError::MethodNotAllowed { .. }) {
                let arities = allowlist::method_arities(&object_checked.meta.ty, property);
                if !arities.is_empty() {
                    let arity_list = arities
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    message.push_str(&format!(" (allowed arities: {arity_list})"));
                }
            }
            self.error(span, message, property)
        })?;
        self.extended |= resolved.extended
            || self.holds_object(&object_checked) && object_checked.meta.ty == PainlessType::Def
            || matches!(&resolved.return_type,
                PainlessType::Object(name) if matches!(name.as_str(), "Iterator" | "Matcher"));
        if self.open_returns
            && object_checked.meta.ty == PainlessType::Def
            && allowlist::return_type_varies(property, arguments.len(), &resolved.return_type)
        {
            resolved.return_type = PainlessType::Def;
        }
        let callee_typed = TypedExpr::new(
            TypedExprKind::Member {
                object: Box::new(object_checked.expr),
                property: property.to_owned(),
                null_safe: member_null_safe,
            },
            PainlessType::Function,
            callee_span,
        );
        Ok(ExprResult::new(
            TypedExprKind::Call {
                callee: Box::new(callee_typed),
                arguments: typed_args,
                resolved: Some(resolved.clone()),
                null_safe: null_safe || member_null_safe,
            },
            ValueMeta::simple(resolved.return_type),
            span,
        ))
    }

    fn check_call(
        &mut self,
        callee: &Expr,
        arguments: &[Expr],
        null_safe: bool,
        span: Span,
    ) -> CompileResult<ExprResult> {
        if let Expr::Ident {
            name,
            span: ident_span,
        } = callee
        {
            if name == "emit" {
                if self.context != ScriptContext::Derived {
                    return Err(self.error(
                        *ident_span,
                        format!(
                            "global 'emit' is not available in context '{}'; it is only allowed in: derived",
                            self.context
                        ),
                        "emit",
                    ));
                }
                if arguments.is_empty() || arguments.len() > 2 {
                    return Err(self.error(
                        span,
                        format!(
                            "emit(...) expects 1 argument, or 2 for a geo_point, got {}",
                            arguments.len()
                        ),
                        "emit",
                    ));
                }
                let mut checked = Vec::with_capacity(arguments.len());
                for arg in arguments {
                    let argument = self.check_expr(arg)?;
                    if matches!(argument.meta.ty, PainlessType::Void) {
                        return Err(self.error(
                            argument.expr.span,
                            "emit(...) cannot emit a void value",
                            "void",
                        ));
                    }
                    checked.push(argument);
                }
                // `emit(lat, lon)` emits the pair as a list.
                let argument = if checked.len() == 2 {
                    let elements = checked.into_iter().map(|a| a.expr).collect();
                    ExprResult::new(
                        TypedExprKind::ListLiteral { elements },
                        ValueMeta::simple(PainlessType::Object("List".to_owned())),
                        span,
                    )
                } else {
                    checked.remove(0)
                };
                let callee_typed = TypedExpr::new(
                    TypedExprKind::Ident {
                        name: "emit".to_owned(),
                    },
                    PainlessType::Function,
                    *ident_span,
                );
                return Ok(ExprResult::new(
                    TypedExprKind::Call {
                        callee: Box::new(callee_typed),
                        arguments: vec![argument.expr],
                        resolved: None,
                        null_safe,
                    },
                    ValueMeta::simple(PainlessType::Void),
                    span,
                ));
            }
            if let Some(expected_arity) = match name.as_str() {
                "decayNumericLinear" | "decayNumericExp" | "decayNumericGauss" => Some(5usize),
                "sigmoid" => Some(3usize),
                "saturation" => Some(2usize),
                "decayGeoLinear" | "decayGeoExp" | "decayGeoGauss" | "decayDateLinear"
                | "decayDateExp" | "decayDateGauss"
                    if self.context == ScriptContext::Score =>
                {
                    Some(5usize)
                }
                "randomScore" if self.context == ScriptContext::Score => {
                    Some(arguments.len().clamp(1, 2))
                }
                "termFreq" | "totalTermFreq" | "docFreq"
                    if self.context == ScriptContext::Score =>
                {
                    Some(2usize)
                }
                "sumTotalTermFreq" | "sumDocFreq" if self.context == ScriptContext::Score => {
                    Some(1usize)
                }
                _ => None,
            } {
                if arguments.len() != expected_arity {
                    return Err(self.error(
                        span,
                        format!(
                            "function '{name}' expects {expected_arity} argument(s), got {}",
                            arguments.len()
                        ),
                        name,
                    ));
                }
                let mut typed_args = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    let checked = self.check_expr(argument)?;
                    let object_helper = name.starts_with("decayGeo")
                        || name.starts_with("decayDate")
                        || name == "randomScore"
                        || name.ends_with("TermFreq")
                        || name.ends_with("DocFreq")
                        || name == "termFreq"
                        || name == "docFreq";
                    if !object_helper
                        && !matches!(checked.meta.ty, PainlessType::Def)
                        && !checked.meta.ty.is_numeric()
                    {
                        return Err(self.error(
                            argument.span(),
                            format!(
                                "argument to '{name}' must be numeric, found '{}'",
                                checked.meta.ty
                            ),
                            checked.meta.ty.name(),
                        ));
                    }
                    typed_args.push(checked.expr);
                }
                let callee_typed = TypedExpr::new(
                    TypedExprKind::Ident { name: name.clone() },
                    PainlessType::Function,
                    *ident_span,
                );
                let resolved = crate::ir::ResolvedMethod {
                    owner: "ScoreHelpers".to_owned(),
                    name: name.clone(),
                    arity: expected_arity,
                    return_type: PainlessType::Double,
                    is_static: true,
                    extended: false,
                };
                return Ok(ExprResult::new(
                    TypedExprKind::Call {
                        callee: Box::new(callee_typed),
                        arguments: typed_args,
                        resolved: Some(resolved),
                        null_safe,
                    },
                    ValueMeta::simple(PainlessType::Double),
                    span,
                ));
            }
            if let Some(local_meta) = self.lookup_local(name) {
                let callee_checked = self.check_expr(callee)?;
                let callable = matches!(local_meta.ty, PainlessType::Function | PainlessType::Def);
                if !callable {
                    return Err(self.error(
                        span,
                        format!("value '{name}' of type '{}' is not callable", local_meta.ty),
                        name,
                    ));
                }
                let mut typed_args = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    let checked = self.check_expr(argument)?;
                    if matches!(checked.meta.ty, PainlessType::Void) {
                        return Err(self.error(
                            checked.expr.span,
                            "call argument cannot be void",
                            "void",
                        ));
                    }
                    typed_args.push(checked.expr);
                }
                return Ok(ExprResult::new(
                    TypedExprKind::Call {
                        callee: Box::new(callee_checked.expr),
                        arguments: typed_args,
                        resolved: None,
                        null_safe,
                    },
                    ValueMeta::simple(PainlessType::Def),
                    span,
                ));
            }
            if let Some(sig) = self
                .functions
                .iter()
                .find(|sig| sig.name == *name && sig.arity == arguments.len())
                .cloned()
            {
                let mut typed_args = Vec::with_capacity(arguments.len());
                for (index, argument) in arguments.iter().enumerate() {
                    let checked = self.check_expr(argument)?;
                    let expected = &sig.param_tys[index];
                    if !is_assignable(expected, &checked.meta.ty) {
                        return Err(self.error(
                            argument.span(),
                            format!(
                                "argument {} to function '{}' has type '{}', expected '{}'",
                                index + 1,
                                name,
                                checked.meta.ty,
                                expected
                            ),
                            checked.meta.ty.name(),
                        ));
                    }
                    typed_args.push(checked.expr);
                }
                let callee_typed = TypedExpr::new(
                    TypedExprKind::Ident { name: name.clone() },
                    PainlessType::Function,
                    *ident_span,
                );
                return Ok(ExprResult::new(
                    TypedExprKind::Call {
                        callee: Box::new(callee_typed),
                        arguments: typed_args,
                        resolved: None,
                        null_safe,
                    },
                    ValueMeta::simple(sig.return_ty),
                    span,
                ));
            }
            if self.functions.iter().any(|sig| sig.name == *name) {
                let arities: Vec<String> = self
                    .functions
                    .iter()
                    .filter(|sig| sig.name == *name)
                    .map(|sig| sig.arity.to_string())
                    .collect();
                return Err(self.error(
                    span,
                    format!(
                        "function '{name}' has no overload with {} argument(s) (allowed arities: {})",
                        arguments.len(),
                        arities.join(", ")
                    ),
                    name,
                ));
            }
            if ScriptContext::global_contexts(name).is_some() {
                return Err(self.error(span, format!("global '{name}' is not callable"), name));
            }
            if let Some(canonical) = canonical_class_name(name) {
                return Err(self.error(span, format!("class '{canonical}' is not callable"), name));
            }
            if name.chars().next().is_some_and(char::is_uppercase) {
                return Err(self.error(
                    span,
                    format!(
                        "class '{name}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
                    ),
                    name,
                ));
            }
            return Err(self.error(span, format!("unknown function or variable '{name}'"), name));
        }

        if let Expr::Member {
            object,
            property,
            null_safe: member_null_safe,
            ..
        } = callee
        {
            if matches!(object.as_ref(), Expr::This { .. })
                && let Some(sig) = self
                    .functions
                    .iter()
                    .find(|sig| sig.name == *property && sig.arity == arguments.len())
                    .cloned()
            {
                let object_checked = self.check_expr(object)?;
                let mut typed_args = Vec::with_capacity(arguments.len());
                for (index, argument) in arguments.iter().enumerate() {
                    let checked = self.check_expr(argument)?;
                    let expected = &sig.param_tys[index];
                    if !is_assignable(expected, &checked.meta.ty) {
                        return Err(self.error(
                            argument.span(),
                            format!(
                                "argument {} to method '{}' has type '{}', expected '{}'",
                                index + 1,
                                property,
                                checked.meta.ty,
                                expected
                            ),
                            checked.meta.ty.name(),
                        ));
                    }
                    typed_args.push(checked.expr);
                }
                let callee_typed = TypedExpr::new(
                    TypedExprKind::Member {
                        object: Box::new(object_checked.expr),
                        property: property.clone(),
                        null_safe: *member_null_safe,
                    },
                    PainlessType::Function,
                    callee.span(),
                );
                return Ok(ExprResult::new(
                    TypedExprKind::Call {
                        callee: Box::new(callee_typed),
                        arguments: typed_args,
                        resolved: None,
                        null_safe,
                    },
                    ValueMeta::simple(sig.return_ty),
                    span,
                ));
            }
            let class = self.class_path(object);
            let object: &Expr = class.as_ref().unwrap_or(object);
            let object_checked = self.check_expr(object)?;
            return self.check_member_call_on(
                object,
                object_checked,
                callee.span(),
                property,
                *member_null_safe,
                arguments,
                null_safe,
                span,
            );
        }

        let callee_checked = self.check_expr(callee)?;
        let callable = matches!(
            callee_checked.meta.ty,
            PainlessType::Function | PainlessType::Def
        );
        if !callable {
            return Err(self.error(
                span,
                format!("value of type '{}' is not callable", callee_checked.meta.ty),
                callee_checked.meta.ty.name(),
            ));
        }
        let mut typed_args = Vec::with_capacity(arguments.len());
        for argument in arguments {
            let checked = self.check_expr(argument)?;
            if matches!(checked.meta.ty, PainlessType::Void) {
                return Err(self.error(checked.expr.span, "call argument cannot be void", "void"));
            }
            typed_args.push(checked.expr);
        }
        Ok(ExprResult::new(
            TypedExprKind::Call {
                callee: Box::new(callee_checked.expr),
                arguments: typed_args,
                resolved: None,
                null_safe,
            },
            ValueMeta::simple(PainlessType::Def),
            span,
        ))
    }

    fn check_member(
        &mut self,
        object: &Expr,
        property: &str,
        null_safe: bool,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let class = self.class_path(object);
        let object: &Expr = class.as_ref().unwrap_or(object);
        if class.is_none()
            && let Some(path) = qualified_path(object)
        {
            let full = format!("{path}.{property}");
            if full.matches('.').count() >= 2
                && let Some(root) = root_ident(object)
                && !self.is_local(root)
                && ScriptContext::global_contexts(root).is_none()
                && canonical_class_name(root).is_none()
                && root.chars().next().is_some_and(char::is_lowercase)
                && canonical_class_name(&full).is_none()
            {
                return Err(self.error(
                    span,
                    format!(
                        "class '{full}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
                    ),
                    full,
                ));
            }
        }
        let object_checked = self.check_expr(object)?;
        self.check_member_on(object, object_checked, property, null_safe, span)
    }

    fn check_member_on(
        &mut self,
        object: &Expr,
        object_checked: ExprResult,
        property: &str,
        null_safe: bool,
        span: Span,
    ) -> CompileResult<ExprResult> {
        if property == "class" {
            return Err(self.error(
                span,
                "field 'class' is not allowed by the OpenSearch 3.10.1 Painless allowlist",
                property,
            ));
        }
        let index = property
            .parse::<i32>()
            .ok()
            .filter(|_| property.bytes().all(|byte| byte.is_ascii_digit()));
        if matches!(object_checked.meta.ty, PainlessType::Def) {
            let of_global = matches!(object, Expr::Ident { name, .. } if !self.is_local(name));
            if !of_global && (index.is_some() || property == "length") {
                self.extended = true;
            }
            if let Expr::Ident { name, .. } = object
                && self.object_locals.contains(name)
            {
                self.extended = true;
            }
            return Ok(ExprResult::new(
                TypedExprKind::Member {
                    object: Box::new(object_checked.expr),
                    property: property.to_owned(),
                    null_safe,
                },
                ValueMeta::simple(PainlessType::Def),
                span,
            ));
        }
        if matches!(object_checked.meta.ty, PainlessType::Null) {
            if null_safe {
                return Ok(ExprResult::new(
                    TypedExprKind::Member {
                        object: Box::new(object_checked.expr),
                        property: property.to_owned(),
                        null_safe,
                    },
                    ValueMeta::simple(PainlessType::Null),
                    span,
                ));
            }
            return Err(self.error(
                span,
                format!("cannot access field '{property}' on null"),
                property,
            ));
        }
        // `doc.field` and `map.key` are shorthand for `doc['field']` and `map['key']`.
        if let PainlessType::Object(name) = &object_checked.meta.ty
            && (matches!(name.as_str(), "Doc" | "Map" | "HashMap")
                || (name != "Properties" && allowlist::ext::is_subclass(name, "Map")))
        {
            let key = Expr::Literal {
                value: Literal::String(property.to_owned()),
                span,
            };
            return self.check_index_on(object_checked, &key, null_safe, span);
        }
        if let Some(index) = index
            && matches!(&object_checked.meta.ty,
                PainlessType::Object(name) if is_list(name) || name == "DocValues")
        {
            let key = Expr::Literal {
                value: Literal::Int(i64::from(index)),
                span,
            };
            return self.check_index_on(object_checked, &key, null_safe, span);
        }
        let field = match resolve_field(&object_checked.meta.ty, property) {
            Ok(field) => {
                self.extended |= field.extended;
                field
            }
            Err(err) => {
                // `x.name` reads `x.getName()` or `x.isName()` when the class has no such field.
                if let Some(first) = property.chars().next() {
                    let rest = &property[first.len_utf8()..];
                    let cap = format!("{}{rest}", first.to_uppercase());
                    for prefix in ["get", "is"] {
                        let getter = format!("{prefix}{cap}");
                        if resolve_method(&object_checked.meta.ty, &getter, 0, &[]).is_ok() {
                            return self.check_member_call_on(
                                object,
                                object_checked,
                                span,
                                &getter,
                                null_safe,
                                &[],
                                null_safe,
                                span,
                            );
                        }
                    }
                }
                if !matches!(&object_checked.meta.ty, PainlessType::Object(name) if name == "DocValues")
                {
                    return Err(self.map_allowlist_error(span, property, err));
                }
                // The kind of the field is known only when the script runs.
                self.extended = true;
                ResolvedField {
                    owner: "DocValues".to_owned(),
                    name: property.to_owned(),
                    field_type: PainlessType::Def,
                    is_static: false,
                    writable: false,
                    extended: true,
                }
            }
        };
        Ok(ExprResult::new(
            TypedExprKind::Member {
                object: Box::new(object_checked.expr),
                property: property.to_owned(),
                null_safe,
            },
            ValueMeta::simple(field.field_type),
            span,
        ))
    }

    fn check_index(
        &mut self,
        object: &Expr,
        index: &Expr,
        null_safe: bool,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let object_checked = self.check_expr(object)?;
        self.check_index_on(object_checked, index, null_safe, span)
    }

    fn check_index_on(
        &mut self,
        object_checked: ExprResult,
        index: &Expr,
        null_safe: bool,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let index_checked = self.check_expr(index)?;
        let index_ty = &index_checked.meta.ty;
        let result_meta = match &object_checked.meta.ty {
            PainlessType::Def => ValueMeta::simple(PainlessType::Def),
            PainlessType::Null if null_safe => ValueMeta::simple(PainlessType::Null),
            PainlessType::Array => {
                if !matches!(index_ty, PainlessType::Def) && !index_ty.is_integral() {
                    return Err(self.error(
                        span,
                        format!("array index must be integral, found '{index_ty}'"),
                        index_ty.name(),
                    ));
                }
                object_checked
                    .meta
                    .element
                    .as_deref()
                    .cloned()
                    .unwrap_or_else(|| ValueMeta::simple(PainlessType::Def))
            }
            PainlessType::Object(name) if name == "Doc" => {
                if !matches!(index_ty, PainlessType::String | PainlessType::Def) {
                    return Err(self.error(
                        span,
                        format!("doc field name must be a String, found '{index_ty}'"),
                        index_ty.name(),
                    ));
                }
                ValueMeta::simple(PainlessType::Object("DocValues".to_owned()))
            }
            PainlessType::Object(name) if name == "DocValues" => {
                if !matches!(index_ty, PainlessType::Def) && !index_ty.is_integral() {
                    return Err(self.error(
                        span,
                        format!("doc values index must be integral, found '{index_ty}'"),
                        index_ty.name(),
                    ));
                }
                ValueMeta::simple(PainlessType::Def)
            }
            PainlessType::Object(name) if is_list(name) => {
                if !matches!(index_ty, PainlessType::Def) && !index_ty.is_integral() {
                    return Err(self.error(
                        span,
                        format!("list index must be integral, found '{index_ty}'"),
                        index_ty.name(),
                    ));
                }
                ValueMeta::simple(PainlessType::Def)
            }
            PainlessType::Object(name)
                if matches!(name.as_str(), "Map" | "HashMap")
                    || allowlist::ext::is_subclass(name, "Map") =>
            {
                if matches!(index_ty, PainlessType::Void) {
                    return Err(self.error(span, "map key cannot be void", "void"));
                }
                ValueMeta::simple(PainlessType::Def)
            }
            PainlessType::Object(name) if name == "Ctx" => {
                return Err(self.error(span, "ctx does not support bracket indexing", "ctx"));
            }
            other => {
                if matches!(other, PainlessType::Null) {
                    return Err(self.error(span, "cannot index into null", "null"));
                }
                return Err(self.error(
                    span,
                    format!("type '{other}' does not support indexing"),
                    other.name(),
                ));
            }
        };
        Ok(ExprResult::new(
            TypedExprKind::Index {
                object: Box::new(object_checked.expr),
                index: Box::new(index_checked.expr),
                null_safe,
            },
            result_meta,
            span,
        ))
    }

    fn check_method_ref(
        &mut self,
        receiver: &Expr,
        method: &str,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let class = self.class_path(receiver);
        let receiver: &Expr = class.as_ref().unwrap_or(receiver);
        if let Expr::Ident {
            name,
            span: ident_span,
        } = receiver
        {
            if self.is_local(name) {
                let checked = self.check_expr(receiver)?;
                self.ensure_method_exists(&checked.meta.ty, method, span)?;
                return Ok(ExprResult::new(
                    TypedExprKind::MethodRef {
                        receiver: Box::new(checked.expr),
                        method: method.to_owned(),
                    },
                    ValueMeta::simple(PainlessType::Function),
                    span,
                ));
            }
            if let Some(canonical) = canonical_class_name(name) {
                let Some(spec) = allowlist::allowlist_class(canonical) else {
                    return Err(self.error(
                        span,
                        format!(
                            "class '{name}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
                        ),
                        name,
                    ));
                };
                let allowed = if method == "new" {
                    !spec.constructors.is_empty()
                } else if spec.methods.iter().any(|sig| sig.name == method) {
                    self.extended |= allowlist::ext::is_extended_class(canonical);
                    true
                } else {
                    self.extended = true;
                    allowlist::ext::has_method(canonical, method)
                };
                if !allowed {
                    return Err(self.error(
                        span,
                        format!(
                            "method '{method}' is not allowed on class '{canonical}' by the OpenSearch 3.10.1 Painless allowlist"
                        ),
                        method,
                    ));
                }
                let class_ty = type_from_class_name(canonical).unwrap_or(PainlessType::Def);
                let receiver_typed = TypedExpr::new(
                    TypedExprKind::Ident { name: name.clone() },
                    class_ty,
                    *ident_span,
                );
                return Ok(ExprResult::new(
                    TypedExprKind::MethodRef {
                        receiver: Box::new(receiver_typed),
                        method: method.to_owned(),
                    },
                    ValueMeta::simple(PainlessType::Function),
                    span,
                ));
            }
            if name.chars().next().is_some_and(char::is_uppercase) {
                return Err(self.error(
                    span,
                    format!(
                        "class '{name}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
                    ),
                    name,
                ));
            }
        }
        if let Expr::This { span: this_span } = receiver {
            if !self.functions.iter().any(|sig| sig.name == method) {
                return Err(self.error(
                    span,
                    format!(
                        "method reference 'this::{method}' does not name a declared helper function"
                    ),
                    method,
                ));
            }
            let receiver_typed = TypedExpr::new(
                TypedExprKind::This,
                PainlessType::Object("Script".to_owned()),
                *this_span,
            );
            return Ok(ExprResult::new(
                TypedExprKind::MethodRef {
                    receiver: Box::new(receiver_typed),
                    method: method.to_owned(),
                },
                ValueMeta::simple(PainlessType::Function),
                span,
            ));
        }
        let checked = self.check_expr(receiver)?;
        self.ensure_method_exists(&checked.meta.ty, method, span)?;
        Ok(ExprResult::new(
            TypedExprKind::MethodRef {
                receiver: Box::new(checked.expr),
                method: method.to_owned(),
            },
            ValueMeta::simple(PainlessType::Function),
            span,
        ))
    }

    fn ensure_method_exists(
        &mut self,
        receiver: &PainlessType,
        method: &str,
        span: Span,
    ) -> CompileResult<()> {
        if matches!(receiver, PainlessType::Def) {
            let exists = allowlist::ALLOWLIST_CLASSES
                .iter()
                .any(|spec| spec.methods.iter().any(|sig| sig.name == method));
            if exists {
                return Ok(());
            }
            if allowlist::ext::any_method(method) {
                self.extended = true;
                return Ok(());
            }
        } else if let Some(class) = allowlist::receiver_class_name(receiver)
            && allowlist::allowlist_class(class)
                .is_some_and(|spec| spec.methods.iter().any(|sig| sig.name == method))
        {
            return Ok(());
        } else if let Some(class) = allowlist::receiver_class_name(receiver)
            && allowlist::ext::has_method(class, method)
        {
            self.extended = true;
            return Ok(());
        }
        Err(self.error(
            span,
            format!(
                "method '{method}' is not allowed on '{receiver}' by the OpenSearch 3.10.1 Painless allowlist"
            ),
            method,
        ))
    }

    fn check_lambda(
        &mut self,
        parameters: &[crate::ast::LambdaParameter],
        body: &LambdaBody,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let scope_depth = self.scopes.len();
        self.push_scope();
        let mut typed_params = Vec::with_capacity(parameters.len());
        for parameter in parameters {
            let meta = match &parameter.param_type {
                Some(type_ref) => self.resolve_type_ref(type_ref)?,
                None => ValueMeta::simple(PainlessType::Def),
            };
            let unboxed_kind = meta.unboxed_kind();
            if let Err(err) = self.define_local(&parameter.name, meta.clone(), parameter.span) {
                self.pop_scope();
                return Err(err);
            }
            typed_params.push(TypedLambdaParameter {
                ty: meta.ty,
                unboxed_kind,
                name: parameter.name.clone(),
                span: parameter.span,
            });
        }
        self.lambda_scopes.push(LambdaCaptureScope {
            scope_depth,
            captures: Vec::new(),
        });
        self.return_targets.push(ReturnTarget::Lambda);
        let body_result = match body {
            LambdaBody::Expr(expr) => self.check_expr(expr).map(|checked| {
                self.keep(&checked);
                TypedLambdaBody::Expr(Box::new(checked.expr))
            }),
            LambdaBody::Block(block) => self.check_block(block).map(TypedLambdaBody::Block),
        };
        self.return_targets.pop();
        let captures = self
            .lambda_scopes
            .pop()
            .map(|s| s.captures)
            .unwrap_or_default();
        self.pop_scope();
        let body = body_result?;
        Ok(ExprResult::new(
            TypedExprKind::Lambda {
                parameters: typed_params,
                body,
                captures,
            },
            ValueMeta::simple(PainlessType::Function),
            span,
        ))
    }

    fn check_new_object(
        &mut self,
        type_ref: &TypeRef,
        arguments: &[Expr],
        span: Span,
    ) -> CompileResult<ExprResult> {
        let _ = self.resolve_type_ref(type_ref)?;
        let mut typed_args = Vec::with_capacity(arguments.len());
        let mut arg_types = Vec::with_capacity(arguments.len());
        for argument in arguments {
            let checked = self.check_expr(argument)?;
            if matches!(checked.meta.ty, PainlessType::Void) {
                return Err(self.error(
                    checked.expr.span,
                    "constructor argument cannot be void",
                    "void",
                ));
            }
            arg_types.push(checked.meta.ty.clone());
            typed_args.push(checked.expr);
        }
        let resolved = resolve_constructor(&type_ref.name, arguments.len(), &arg_types)
            .map_err(|err| self.map_allowlist_error(span, &type_ref.name, err))?;
        self.extended |= resolved.extended;
        Ok(ExprResult::new(
            TypedExprKind::NewObject {
                type_ref: type_ref.clone(),
                arguments: typed_args,
            },
            ValueMeta::simple(resolved.return_type),
            span,
        ))
    }

    /// `new int[2][3]`: arrays in an array, all of them filled.
    fn check_array_of_arrays<'a>(
        &mut self,
        element_type: &TypeRef,
        sizes: impl Iterator<Item = &'a Expr>,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let meta = self.resolve_type_ref(element_type)?;
        let mut innermost = &meta;
        while let Some(element) = &innermost.element {
            innermost = element;
        }
        let fill = match DefValue::array_default(&innermost.ty).tag() {
            ValueTag::Bool => Literal::Bool(false),
            ValueTag::I32 => Literal::Int(0),
            ValueTag::I64 => Literal::Long(0),
            ValueTag::F64 => Literal::Double(0.0),
            _ => Literal::Null,
        };
        let mut arguments = vec![TypedExpr::new(
            TypedExprKind::Literal(fill),
            innermost.ty.clone(),
            span,
        )];
        for size in sizes {
            let checked = self.check_expr(size)?;
            if !matches!(checked.meta.ty, PainlessType::Def) && !checked.meta.ty.is_integral() {
                return Err(self.error(
                    size.span(),
                    format!("array size must be integral, found '{}'", checked.meta.ty),
                    checked.meta.ty.name(),
                ));
            }
            arguments.push(checked.expr);
        }
        self.extended = true;
        let class = TypedExpr::new(
            TypedExprKind::Ident {
                name: "Array".to_owned(),
            },
            PainlessType::Function,
            span,
        );
        Ok(ExprResult::new(
            TypedExprKind::Call {
                callee: Box::new(class),
                resolved: Some(crate::ir::ResolvedMethod {
                    owner: "Array".to_owned(),
                    name: "newInstance".to_owned(),
                    arity: arguments.len(),
                    return_type: PainlessType::Def,
                    is_static: true,
                    extended: true,
                }),
                arguments,
                null_safe: false,
            },
            ValueMeta::array_of(meta),
            span,
        ))
    }

    /// Whether the value is an object that only extended scripts can keep.
    fn holds_object(&self, value: &ExprResult) -> bool {
        match (&value.meta.ty, &value.expr.kind) {
            (PainlessType::Object(name), _) => is_object_class(name),
            (PainlessType::Def, TypedExprKind::Ident { name }) => self.object_locals.contains(name),
            _ => false,
        }
    }

    /// Notes that a list, a map or a lambda gets this value.
    fn keep(&mut self, value: &ExprResult) {
        self.extended |= self.holds_object(value);
    }

    /// The class that a path like `java.math.RoundingMode` or `Map.Entry` names.
    fn class_path(&self, expr: &Expr) -> Option<Expr> {
        let Expr::Member { span, .. } = expr else {
            return None;
        };
        let path = qualified_path(expr)?;
        let root = root_ident(expr)?;
        if self.is_local(root) || ScriptContext::global_contexts(root).is_some() {
            return None;
        }
        let name = canonical_class_name(&path)?;
        Some(Expr::Ident {
            name: name.to_owned(),
            span: *span,
        })
    }

    fn check_new_array(
        &mut self,
        element_type: &TypeRef,
        size: Option<&Expr>,
        initializer: Option<&[Expr]>,
        span: Span,
    ) -> CompileResult<ExprResult> {
        let element_meta = self.resolve_type_ref(element_type)?;
        if matches!(element_meta.ty, PainlessType::Void) {
            return Err(self.error(span, "array element type cannot be void", "void"));
        }
        let size = match size {
            Some(size) => {
                let checked = self.check_expr(size)?;
                if !matches!(checked.meta.ty, PainlessType::Def) && !checked.meta.ty.is_integral() {
                    return Err(self.error(
                        size.span(),
                        format!("array size must be integral, found '{}'", checked.meta.ty),
                        checked.meta.ty.name(),
                    ));
                }
                Some(Box::new(checked.expr))
            }
            None => None,
        };
        let initializer = match initializer {
            Some(elements) => {
                let mut typed = Vec::with_capacity(elements.len());
                for element in elements {
                    let checked = self.check_expr(element)?;
                    let compatible = Self::meta_assignable(&element_meta, &checked.meta)
                        || (element_meta.ty.is_numeric() && checked.meta.ty.is_numeric());
                    if !compatible {
                        return Err(self.error(
                            element.span(),
                            format!(
                                "array initializer element of type '{}' is not compatible with element type '{}'",
                                checked.meta.ty, element_meta.ty
                            ),
                            checked.meta.ty.name(),
                        ));
                    }
                    self.keep(&checked);
                    typed.push(checked.expr);
                }
                Some(typed)
            }
            None => None,
        };
        let result_meta = ValueMeta::array_of(element_meta.clone());
        Ok(ExprResult::new(
            TypedExprKind::NewArray {
                element_type: element_type.clone(),
                element_ty: element_meta.ty,
                size,
                initializer,
            },
            result_meta,
            span,
        ))
    }
}

// ---------------------------------------------------------------------------
// Type helpers
// ---------------------------------------------------------------------------

/// Classes whose values have no form in lists, maps and lambdas outside of extended scripts.
fn is_object_class(name: &str) -> bool {
    matches!(
        name,
        "ZonedDateTime"
            | "LocalDate"
            | "LocalTime"
            | "LocalDateTime"
            | "Instant"
            | "Duration"
            | "Period"
            | "ZoneId"
            | "ZoneOffset"
            | "Month"
            | "DayOfWeek"
            | "DateTimeFormatter"
            | "ChronoUnit"
            | "Optional"
            | "Stream"
            | "IntStream"
            | "Matcher"
            | "Iterator"
            | "StringBuilder"
            | "StringBuffer"
            | "Collector"
    )
}

/// A method that doc values do not have themselves: one of `List`, or one that fails when the
/// script calls it.
fn method_of_values(method: &str, arg_types: &[PainlessType]) -> ResolvedMethod {
    let list = PainlessType::Object("List".to_owned());
    let mut resolved =
        resolve_method(&list, method, arg_types.len(), arg_types).unwrap_or_else(|_| {
            ResolvedMethod {
                owner: UNKNOWN_DOC_METHOD.to_owned(),
                name: method.to_owned(),
                arity: arg_types.len(),
                return_type: PainlessType::Def,
                is_static: false,
                extended: true,
            }
        });
    resolved.extended = true;
    resolved
}

/// Whether the methods of the receiver may keep their arguments.
fn keeps_arguments(receiver: &PainlessType) -> bool {
    match receiver {
        PainlessType::Def => true,
        PainlessType::Object(name) => matches!(
            name.as_str(),
            "List"
                | "ArrayList"
                | "Map"
                | "HashMap"
                | "Set"
                | "HashSet"
                | "Collection"
                | "Optional"
                | "Objects"
                | "Arrays"
                | "Collections"
        ),
        _ => false,
    }
}

fn is_list(name: &str) -> bool {
    matches!(name, "List" | "ArrayList") || allowlist::ext::is_subclass(name, "List")
}

/// A one-character string constant is a `char` where one is expected.
fn char_constant(checked: ExprResult) -> ExprResult {
    if let TypedExprKind::Literal(Literal::String(text)) = &checked.expr.kind {
        let mut units = text.encode_utf16();
        if let (Some(unit), None) = (units.next(), units.next()) {
            return ExprResult::new(
                TypedExprKind::Literal(Literal::Int(i64::from(unit))),
                ValueMeta::simple(PainlessType::Int),
                checked.expr.span,
            );
        }
    }
    checked
}

fn root_ident(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Ident { name, .. } => Some(name),
        Expr::Member { object, .. } | Expr::Index { object, .. } => root_ident(object),
        _ => None,
    }
}

fn qualified_path(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Ident { name, .. } => Some(name.clone()),
        Expr::Member {
            object, property, ..
        } => {
            let mut path = qualified_path(object)?;
            path.push('.');
            path.push_str(property);
            Some(path)
        }
        _ => None,
    }
}

fn int_literal_value(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Literal {
            value: Literal::Int(value),
            ..
        } => Some(*value),
        Expr::Unary {
            op: UnaryOp::Neg,
            operand,
            ..
        } => int_literal_value(operand).and_then(|value| value.checked_neg()),
        Expr::Unary {
            op: UnaryOp::Pos,
            operand,
            ..
        } => int_literal_value(operand),
        _ => None,
    }
}

fn int_literal_fits(expr: &Expr, target: &PainlessType) -> bool {
    let Some(value) = int_literal_value(expr) else {
        return false;
    };
    match target {
        PainlessType::Byte => i64::from(i8::MIN) <= value && value <= i64::from(i8::MAX),
        PainlessType::Short => i64::from(i16::MIN) <= value && value <= i64::from(i16::MAX),
        PainlessType::Char => 0 <= value && value <= i64::from(u16::MAX),
        _ => false,
    }
}

fn is_exception_type(ty: &PainlessType) -> bool {
    match ty {
        PainlessType::Object(name) => canonical_class_name(name).is_some_and(|canonical| {
            matches!(
                canonical,
                "Exception" | "IllegalArgumentException" | "IllegalStateException"
            ) || [
                "Exception",
                "IllegalArgumentException",
                "IllegalStateException",
            ]
            .into_iter()
            .any(|class| allowlist::ext::is_subclass(canonical, class))
        }),
        _ => false,
    }
}

fn unary_numeric_promotion(ty: &PainlessType) -> PainlessType {
    match ty {
        PainlessType::Def => PainlessType::Def,
        PainlessType::Double => PainlessType::Double,
        PainlessType::Float => PainlessType::Float,
        PainlessType::Long => PainlessType::Long,
        PainlessType::Byte | PainlessType::Short | PainlessType::Char | PainlessType::Int => {
            PainlessType::Int
        }
        other => other.clone(),
    }
}

fn binary_numeric_promotion(left: &PainlessType, right: &PainlessType) -> PainlessType {
    match (left, right) {
        (PainlessType::Double, _) | (_, PainlessType::Double) => PainlessType::Double,
        (PainlessType::Float, _) | (_, PainlessType::Float) => PainlessType::Float,
        (PainlessType::Long, _) | (_, PainlessType::Long) => PainlessType::Long,
        _ => PainlessType::Int,
    }
}

fn common_type(left: &PainlessType, right: &PainlessType) -> PainlessType {
    if left == right {
        return left.clone();
    }
    if matches!(left, PainlessType::Def) || matches!(right, PainlessType::Def) {
        return PainlessType::Def;
    }
    if left.is_numeric() && right.is_numeric() {
        return binary_numeric_promotion(left, right);
    }
    match (left, right) {
        (PainlessType::Null, other) | (other, PainlessType::Null) if other.is_reference() => {
            other.clone()
        }
        (PainlessType::Null, PainlessType::Null) => PainlessType::Null,
        (a, b) if is_assignable(a, b) => a.clone(),
        (a, b) if is_assignable(b, a) => b.clone(),
        _ => PainlessType::Def,
    }
}

fn is_castable(target: &PainlessType, source: &PainlessType) -> bool {
    if matches!(target, PainlessType::Def | PainlessType::Void)
        || matches!(source, PainlessType::Def | PainlessType::Null)
    {
        return true;
    }
    if target == source {
        return true;
    }
    if target.is_numeric() && source.is_numeric() {
        return true;
    }
    if target.is_reference() && source.is_reference() {
        return is_assignable(target, source) || is_assignable(source, target);
    }
    // Boxing/unboxing casts through wrappers are allowed when compatible.
    is_assignable(target, source) || is_assignable(source, target)
}

fn compound_assignable(target: &PainlessType, computed: &PainlessType) -> bool {
    if matches!(target, PainlessType::Def) || matches!(computed, PainlessType::Def) {
        return true;
    }
    if target.is_numeric() && computed.is_numeric() {
        return true;
    }
    is_assignable(target, computed)
}

fn is_true_literal(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Literal {
            value: Literal::Bool(true),
            ..
        }
    )
}

/// Whether a loop body has no statement at all.
fn is_empty_body(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Block(block) => block.statements.is_empty(),
        Stmt::Empty { .. } => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_member_is_shorthand_for_index() {
        compile_to_ir("return doc.price.value;", ScriptContext::Field).expect("compile");
        compile_to_ir("return doc.tags[0];", ScriptContext::Field).expect("compile");
    }

    #[test]
    fn getter_shorthand_reads_bean_property() {
        compile_to_ir(
            "return Instant.ofEpochMilli(0L).atZone(ZoneId.of('UTC')).dayOfWeekEnum.value;",
            ScriptContext::Field,
        )
        .expect("compile");
    }

    #[test]
    fn endless_loop_without_exit_is_refused() {
        let err =
            compile_to_ir("while (true) {}", ScriptContext::Field).expect_err("must not compile");
        assert!(err.to_string().contains("no paths escape from while loop"));
        compile_to_ir("while (true) { int x = 1; }", ScriptContext::Field).expect("compile");
    }

    #[test]
    fn integer_division_stays_integral() {
        let ir = compile_to_ir("return 5 / 2;", ScriptContext::Score).expect("compile");
        assert_eq!(ir.statements.last().expect("stmt").span().line, 1);
        let TypedStmt::Return {
            value: Some(expr), ..
        } = ir.statements.last().expect("return")
        else {
            panic!("expected return");
        };
        assert_eq!(expr.ty, PainlessType::Int);
        assert_eq!(expr.unboxed_kind, crate::ir::UnboxedKind::I32);
        let long = compile_to_ir("return 5L / 2L;", ScriptContext::Score).expect("compile long");
        let TypedStmt::Return {
            value: Some(expr), ..
        } = long.statements.last().expect("return")
        else {
            panic!("expected return");
        };
        assert_eq!(expr.ty, PainlessType::Long);
        assert_eq!(expr.unboxed_kind, crate::ir::UnboxedKind::I64);
    }

    #[test]
    fn rejects_forbidden_class_and_method() {
        let err = compile_to_ir("return new File('x');", ScriptContext::PainlessTest)
            .expect_err("File must be rejected");
        assert!(err.reason.contains("File"));
        assert!(err.reason.contains("allowlist"));
        let err = compile_to_ir("params.x.getClass()", ScriptContext::PainlessTest)
            .expect_err("getClass must be rejected");
        assert!(err.reason.contains("getClass"));
    }

    #[test]
    fn compatibility_scores_dynamic_values() {
        assert!(
            allowlist::compatibility_score(allowlist::TypeDesc::Int, &PainlessType::Def).is_some()
        );
        assert!(
            allowlist::compatibility_score(allowlist::TypeDesc::String, &PainlessType::Int)
                .is_none()
        );
    }
}
