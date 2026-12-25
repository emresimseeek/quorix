//! Refuses statements whose result nothing uses.

use crate::ast::{BinaryOp, Expr, LambdaBody, Literal, Script, Stmt, UnaryOp};
use crate::error::{CompileError, CompileResult};
use crate::token::Span;

/// Checks a script that is valid otherwise.
pub(super) fn check_statements(script: &Script) -> CompileResult<()> {
    check_all(&script.statements, true)
}

fn check_all(statements: &[Stmt], last_source: bool) -> CompileResult<()> {
    for (index, statement) in statements.iter().enumerate() {
        check(statement, last_source && index + 1 == statements.len())?;
    }
    Ok(())
}

/// `last` is set for the statement whose value the script or the function returns.
fn check(statement: &Stmt, last: bool) -> CompileResult<()> {
    match statement {
        Stmt::Block(block) => check_all(&block.statements, last),
        Stmt::VarDecl(declaration) => {
            for init in declaration
                .declarators
                .iter()
                .filter_map(|one| one.init.as_ref())
            {
                check_lambdas(init)?;
            }
            Ok(())
        }
        Stmt::Function(function) => check_all(&function.body.statements, true),
        Stmt::Expr { expr, .. } => {
            if !last {
                refuse_unused(expr)?;
            }
            check_lambdas(expr)
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            check(then_branch, last)?;
            else_branch
                .as_deref()
                .map_or(Ok(()), |branch| check(branch, last))
        }
        Stmt::For {
            init, update, body, ..
        } => {
            if let Some(init) = init {
                check(init, false)?;
            }
            for expr in update {
                refuse_unused(expr)?;
            }
            check(body, false)
        }
        Stmt::ForEach { body, .. } | Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
            check(body, false)
        }
        Stmt::Try {
            body,
            catches,
            finally,
            ..
        } => {
            check_all(&body.statements, last)?;
            for catch in catches {
                check_all(&catch.body.statements, last)?;
            }
            finally
                .as_ref()
                .map_or(Ok(()), |block| check_all(&block.statements, false))
        }
        Stmt::Return {
            value: Some(value), ..
        } => check_lambdas(value),
        Stmt::Return { .. }
        | Stmt::Break { .. }
        | Stmt::Continue { .. }
        | Stmt::Throw { .. }
        | Stmt::Empty { .. } => Ok(()),
    }
}

/// Looks into the bodies of the lambdas that a call gets.
fn check_lambdas(expr: &Expr) -> CompileResult<()> {
    match expr {
        Expr::Lambda {
            body: LambdaBody::Block(block),
            ..
        } => check_all(&block.statements, true),
        Expr::Lambda {
            body: LambdaBody::Expr(body),
            ..
        } => check_lambdas(body),
        Expr::Call {
            callee, arguments, ..
        } => {
            check_lambdas(callee)?;
            arguments.iter().try_for_each(check_lambdas)
        }
        Expr::Member { object, .. } => check_lambdas(object),
        Expr::Assignment { value, .. } => check_lambdas(value),
        _ => Ok(()),
    }
}

fn refuse_unused(expr: &Expr) -> CompileResult<()> {
    let refuse = |reason: String, span: Span| {
        Err(CompileError::from_span(
            span,
            format!("not a statement: {reason}"),
            "<script>",
        ))
    };
    match expr {
        Expr::Assignment { .. } | Expr::Postfix { .. } | Expr::Call { .. } => Ok(()),
        Expr::NewObject { .. } | Expr::This { .. } | Expr::Super { .. } => Ok(()),
        Expr::Unary {
            op: UnaryOp::PreIncrement | UnaryOp::PreDecrement,
            ..
        } => Ok(()),
        Expr::Unary { op, span, .. } => {
            let (name, symbol) = match op {
                UnaryOp::Not => ("boolean not", "!"),
                UnaryOp::BitNot => ("bitwise not", "~"),
                UnaryOp::Neg => ("subtraction", "-"),
                _ => ("addition", "+"),
            };
            refuse(
                format!("result not used from {name} operation [{symbol}]"),
                *span,
            )
        }
        Expr::Binary { op, span, .. } => {
            let (name, symbol) = operation(*op);
            refuse(
                format!("result not used from {name} operation [{symbol}]"),
                *span,
            )
        }
        Expr::Literal { value, span } => refuse(
            match value {
                Literal::Int(number) => format!("numeric constant [{number}] not used"),
                Literal::Long(number) => format!("numeric constant [{number}L] not used"),
                Literal::Float(number) => format!("decimal constant [{number:?}f] not used"),
                Literal::Double(number) => format!("decimal constant [{number:?}] not used"),
                Literal::String(text) => format!("string constant [{text}] not used"),
                Literal::Bool(value) => format!("boolean constant [{value}] not used"),
                Literal::Null => "null constant not used".to_owned(),
                Literal::Regex(regex) => format!(
                    "regex constant [{}] with flags [{}] not used",
                    regex.pattern, regex.flags
                ),
            },
            *span,
        ),
        Expr::Ident { name, span } => refuse(format!("variable [{name}] not used"), *span),
        Expr::ListLiteral { span, .. } => {
            refuse("result not used from list initializer".to_owned(), *span)
        }
        Expr::MapLiteral { span, .. } => {
            refuse("result not used from map initializer".to_owned(), *span)
        }
        Expr::NewArray { span, .. } => refuse("result not used from new array".to_owned(), *span),
        Expr::Ternary { span, .. } => refuse(
            "result not used from conditional operation [?:]".to_owned(),
            *span,
        ),
        Expr::Elvis { span, .. } => refuse(
            "result not used from elvis operation [?:]".to_owned(),
            *span,
        ),
        Expr::Cast { type_ref, span, .. } => refuse(
            format!(
                "result not used from explicit cast with target type [{}]",
                type_ref.name
            ),
            *span,
        ),
        Expr::InstanceOf { type_ref, span, .. } => refuse(
            format!(
                "result not used from instanceof with target type [{}]",
                type_ref.name
            ),
            *span,
        ),
        Expr::Member { span, .. } => {
            refuse("result of dot operator [.] not used".to_owned(), *span)
        }
        Expr::Index { span, .. } => refuse("result of brace operator not used".to_owned(), *span),
        Expr::Lambda { span, .. } => refuse("lambda not used".to_owned(), *span),
        Expr::MethodRef {
            receiver,
            method,
            span,
        } => {
            let symbol = match receiver.as_ref() {
                Expr::Ident { name, .. } => name,
                _ => "this",
            };
            refuse(
                format!("function reference [{symbol}:{method}] not used"),
                *span,
            )
        }
    }
}

fn operation(op: BinaryOp) -> (&'static str, &'static str) {
    match op {
        BinaryOp::Add => ("addition", "+"),
        BinaryOp::Sub => ("subtraction", "-"),
        BinaryOp::Mul => ("multiplication", "*"),
        BinaryOp::Div => ("division", "/"),
        BinaryOp::Mod => ("remainder", "%"),
        BinaryOp::Eq => ("equals", "=="),
        BinaryOp::NotEq => ("not equals", "!="),
        BinaryOp::RefEq => ("reference equals", "==="),
        BinaryOp::RefNotEq => ("reference not equals", "!=="),
        BinaryOp::Match => ("find", "=~"),
        BinaryOp::FullMatch => ("match", "==~"),
        BinaryOp::Lt => ("less than", "<"),
        BinaryOp::Le => ("less than or equals", "<="),
        BinaryOp::Gt => ("greater than", ">"),
        BinaryOp::Ge => ("greater than or equals", ">="),
        BinaryOp::And => ("boolean and", "&&"),
        BinaryOp::Or => ("boolean or", "||"),
        BinaryOp::BitAnd => ("bitwise and", "&"),
        BinaryOp::BitOr => ("bitwise or", "|"),
        BinaryOp::BitXor => ("bitwise xor", "^"),
        BinaryOp::Shl => ("left shift", "<<"),
        BinaryOp::Shr => ("right shift", ">>"),
        BinaryOp::UShr => ("unsigned shift", ">>>"),
    }
}
