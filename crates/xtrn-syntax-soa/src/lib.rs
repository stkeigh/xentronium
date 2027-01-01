// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cache-packed Structure-of-Arrays (`FlatSyntaxStore`) parser for Rust items, generics,
//! traits, `macro_rules!`, Set-of-Scopes hygiene, and Tarski fixed-point module resolution.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use xtrn_lexer::{Span, SymbolId, Token, TokenKind};

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
pub struct NodeId(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(u8)]
pub enum NodeKind {
    IntLit = 0,
    VarRef = 1,
    Deref = 2,
    BoxAlloc = 3,
    Add = 4,
    Sub = 5,
    EqEq = 6,
    LetStmt = 7,
    ReturnStmt = 8,
    IfExpr = 9,
    Block = 10,
    FnDef = 11,
    StructDef = 12,
    FieldDecl = 13,
    EnumDef = 14,
    VariantDecl = 15,
    TraitDef = 16,
    ImplBlock = 17,
    ModDef = 18,
    UseDecl = 19,
    MacroRulesDef = 20,
    MacroInvoke = 21,
    ModuleRoot = 22,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct GenericParamSpec {
    pub name: SymbolId,
    pub is_lifetime: bool,
    pub first_bound: Option<SymbolId>,
}

/// Parallel cache-packed arrays representing parsed Rust syntax without heap pointer trees.
#[derive(Default, Debug)]
pub struct FlatSyntaxStore {
    pub kinds: Vec<NodeKind>,
    pub flags: Vec<u8>,
    pub lhs: Vec<u32>,
    pub rhs: Vec<u32>,
    pub extra: Vec<u32>,
    pub spans: Vec<Span>,
    pub node_lists: Vec<NodeId>,
    pub int_pool: Vec<u64>,
    pub params_pool: Vec<SymbolId>,
    pub generics_pool: Vec<GenericParamSpec>,
    pub path_pool: Vec<SymbolId>,
    pub macro_token_pool: Vec<Token>,
}

impl FlatSyntaxStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_node(
        &mut self,
        kind: NodeKind,
        flags: u8,
        lhs: u32,
        rhs: u32,
        extra: u32,
        span: Span,
    ) -> NodeId {
        let id = NodeId(self.kinds.len() as u32);
        self.kinds.push(kind);
        self.flags.push(flags);
        self.lhs.push(lhs);
        self.rhs.push(rhs);
        self.extra.push(extra);
        self.spans.push(span);
        id
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct ParseError {
    pub message: &'static str,
    pub span: Span,
}

/// Recursive-descent parser emitting directly into `FlatSyntaxStore`.
pub struct SoaParser<'a> {
    tokens: &'a [Token],
    cursor: usize,
    pub store: FlatSyntaxStore,
}

impl<'a> SoaParser<'a> {
    pub fn new(tokens: &'a [Token]) -> Self {
        Self {
            tokens,
            cursor: 0,
            store: FlatSyntaxStore::new(),
        }
    }

    fn peek(&self) -> Token {
        self.tokens.get(self.cursor).copied().unwrap_or(Token {
            kind: TokenKind::Eof,
            span: Span { start: 0, end: 0 },
        })
    }

    fn peek_next(&self) -> Token {
        self.tokens.get(self.cursor + 1).copied().unwrap_or(Token {
            kind: TokenKind::Eof,
            span: Span { start: 0, end: 0 },
        })
    }

    fn bump(&mut self) -> Token {
        let t = self.peek();
        if self.cursor < self.tokens.len() {
            self.cursor += 1;
        }
        t
    }

    fn expect(&mut self, expected: TokenKind, msg: &'static str) -> Result<Token, ParseError> {
        let tok = self.peek();
        if tok.kind == expected {
            Ok(self.bump())
        } else {
            Err(ParseError {
                message: msg,
                span: tok.span,
            })
        }
    }

    fn expect_ident(&mut self, msg: &'static str) -> Result<(SymbolId, Span), ParseError> {
        let tok = self.peek();
        if let TokenKind::Ident(sym) = tok.kind {
            self.bump();
            Ok((sym, tok.span))
        } else {
            Err(ParseError {
                message: msg,
                span: tok.span,
            })
        }
    }

    /// Parses an entire Rust module or crate root containing structs, enums, traits, impls,
    /// functions, nested modules, `use` imports, and `macro_rules!` definitions/invocations.
    pub fn parse_module_items(&mut self) -> Result<NodeId, ParseError> {
        let start = self.peek().span.start;
        let mut items = Vec::new();
        while self.peek().kind != TokenKind::Eof && self.peek().kind != TokenKind::RBrace {
            items.push(self.parse_item()?);
        }
        let end = self.peek().span.end;
        let list_start = self.store.node_lists.len() as u32;
        let list_len = items.len() as u32;
        self.store.node_lists.extend_from_slice(&items);
        Ok(self.store.push_node(
            NodeKind::ModuleRoot,
            0,
            list_start,
            list_len,
            0,
            Span { start, end },
        ))
    }

    pub fn parse_item(&mut self) -> Result<NodeId, ParseError> {
        while self.peek().kind == TokenKind::Hash {
            self.skip_attribute()?;
        }
        let is_pub = if self.peek().kind == TokenKind::KwPub {
            self.bump();
            1u8
        } else {
            0u8
        };

        match self.peek().kind {
            TokenKind::KwFn => self.parse_fn_def(),
            TokenKind::KwStruct => self.parse_struct_def(is_pub),
            TokenKind::KwEnum => self.parse_enum_def(is_pub),
            TokenKind::KwTrait => self.parse_trait_def(is_pub),
            TokenKind::KwImpl => self.parse_impl_block(),
            TokenKind::KwMod => self.parse_mod_def(is_pub),
            TokenKind::KwUse => self.parse_use_decl(is_pub),
            TokenKind::KwMacroRules => self.parse_macro_rules_def(),
            TokenKind::Ident(_) if self.peek_next().kind == TokenKind::Bang => {
                self.parse_macro_invoke()
            }
            _ => Err(ParseError {
                message: "expected top-level Rust item",
                span: self.peek().span,
            }),
        }
    }

    fn skip_attribute(&mut self) -> Result<(), ParseError> {
        self.expect(TokenKind::Hash, "expected `#`")?;
        if self.peek().kind == TokenKind::Bang {
            self.bump();
        }
        self.expect(TokenKind::LBracket, "expected `[` in attribute")?;
        let mut depth = 1u32;
        while depth > 0 && self.peek().kind != TokenKind::Eof {
            match self.bump().kind {
                TokenKind::LBracket => depth += 1,
                TokenKind::RBracket => depth -= 1,
                _ => {}
            }
        }
        Ok(())
    }

    fn parse_optional_generics(&mut self) -> Result<(u32, u16), ParseError> {
        let start = self.store.generics_pool.len() as u32;
        if self.peek().kind != TokenKind::LAngle {
            return Ok((start, 0));
        }
        self.bump();
        while self.peek().kind != TokenKind::RAngle && self.peek().kind != TokenKind::Eof {
            match self.peek().kind {
                TokenKind::Lifetime(lt) => {
                    self.bump();
                    self.store.generics_pool.push(GenericParamSpec {
                        name: lt,
                        is_lifetime: true,
                        first_bound: None,
                    });
                }
                TokenKind::Ident(ty_param) => {
                    self.bump();
                    let mut first_bound = None;
                    if self.peek().kind == TokenKind::Colon {
                        self.bump();
                        let (b_sym, _) = self.expect_ident("expected trait bound")?;
                        first_bound = Some(b_sym);
                        while self.peek().kind == TokenKind::Plus {
                            self.bump();
                            let _ = self.expect_ident("expected additional trait bound")?;
                        }
                    }
                    self.store.generics_pool.push(GenericParamSpec {
                        name: ty_param,
                        is_lifetime: false,
                        first_bound,
                    });
                }
                _ => {
                    return Err(ParseError {
                        message: "expected lifetime or type parameter in `<...>`",
                        span: self.peek().span,
                    });
                }
            }
            if self.peek().kind == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokenKind::RAngle, "expected `>` closing generics")?;
        let len = (self.store.generics_pool.len() as u32 - start) as u16;
        Ok((start, len))
    }

    fn skip_type_annotation(&mut self) -> Result<SymbolId, ParseError> {
        while matches!(
            self.peek().kind,
            TokenKind::Amp | TokenKind::KwMut | TokenKind::Star | TokenKind::Lifetime(_)
        ) {
            self.bump();
        }
        let (head, _) = self.expect_ident("expected type name")?;
        if self.peek().kind == TokenKind::LAngle {
            self.bump();
            let mut depth = 1u32;
            while depth > 0 && self.peek().kind != TokenKind::Eof {
                match self.bump().kind {
                    TokenKind::LAngle => depth += 1,
                    TokenKind::RAngle => depth -= 1,
                    _ => {}
                }
            }
        }
        Ok(head)
    }

    fn parse_struct_def(&mut self, is_pub: u8) -> Result<NodeId, ParseError> {
        let start = self
            .expect(TokenKind::KwStruct, "expected `struct`")?
            .span
            .start;
        let (name, _) = self.expect_ident("expected struct name")?;
        let (_, gen_len) = self.parse_optional_generics()?;

        let mut fields = Vec::new();
        let end = if self.peek().kind == TokenKind::Semi {
            self.bump().span.end
        } else {
            self.expect(TokenKind::LBrace, "expected `{` in struct")?;
            while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
                let f_pub = if self.peek().kind == TokenKind::KwPub {
                    self.bump();
                    1u8
                } else {
                    0u8
                };
                let (f_name, f_span) = self.expect_ident("expected struct field name")?;
                self.expect(TokenKind::Colon, "expected `:` after struct field")?;
                let f_ty = self.skip_type_annotation()?;
                fields.push(self.store.push_node(
                    NodeKind::FieldDecl,
                    f_pub,
                    f_name.0,
                    f_ty.0,
                    0,
                    f_span,
                ));
                if self.peek().kind == TokenKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(TokenKind::RBrace, "expected `}` closing struct")?
                .span
                .end
        };

        let list_start = self.store.node_lists.len() as u32;
        let list_len = fields.len() as u32;
        self.store.node_lists.extend_from_slice(&fields);
        Ok(self.store.push_node(
            NodeKind::StructDef,
            is_pub | ((gen_len as u8) << 1),
            name.0,
            list_start,
            list_len,
            Span { start, end },
        ))
    }

    fn parse_enum_def(&mut self, is_pub: u8) -> Result<NodeId, ParseError> {
        let start = self
            .expect(TokenKind::KwEnum, "expected `enum`")?
            .span
            .start;
        let (name, _) = self.expect_ident("expected enum name")?;
        let (_, gen_len) = self.parse_optional_generics()?;
        self.expect(TokenKind::LBrace, "expected `{` in enum")?;

        let mut variants = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            let (v_name, v_span) = self.expect_ident("expected enum variant")?;
            let mut payload_ty = u32::MAX;
            if self.peek().kind == TokenKind::LParen {
                self.bump();
                payload_ty = self.skip_type_annotation()?.0;
                while self.peek().kind == TokenKind::Comma {
                    self.bump();
                    if self.peek().kind != TokenKind::RParen {
                        let _ = self.skip_type_annotation()?;
                    }
                }
                self.expect(TokenKind::RParen, "expected `)` after tuple variant")?;
            }
            variants.push(self.store.push_node(
                NodeKind::VariantDecl,
                0,
                v_name.0,
                payload_ty,
                0,
                v_span,
            ));
            if self.peek().kind == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        let end = self
            .expect(TokenKind::RBrace, "expected `}` closing enum")?
            .span
            .end;
        let list_start = self.store.node_lists.len() as u32;
        let list_len = variants.len() as u32;
        self.store.node_lists.extend_from_slice(&variants);
        Ok(self.store.push_node(
            NodeKind::EnumDef,
            is_pub | ((gen_len as u8) << 1),
            name.0,
            list_start,
            list_len,
            Span { start, end },
        ))
    }

    fn parse_trait_def(&mut self, is_pub: u8) -> Result<NodeId, ParseError> {
        let start = self
            .expect(TokenKind::KwTrait, "expected `trait`")?
            .span
            .start;
        let (name, _) = self.expect_ident("expected trait name")?;
        let _ = self.parse_optional_generics()?;
        self.expect(TokenKind::LBrace, "expected `{` in trait")?;

        let mut methods = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            methods.push(self.parse_fn_sig_or_def()?);
        }
        let end = self
            .expect(TokenKind::RBrace, "expected `}` closing trait")?
            .span
            .end;
        let list_start = self.store.node_lists.len() as u32;
        let list_len = methods.len() as u32;
        self.store.node_lists.extend_from_slice(&methods);
        Ok(self.store.push_node(
            NodeKind::TraitDef,
            is_pub,
            name.0,
            list_start,
            list_len,
            Span { start, end },
        ))
    }

    fn parse_impl_block(&mut self) -> Result<NodeId, ParseError> {
        let start = self
            .expect(TokenKind::KwImpl, "expected `impl`")?
            .span
            .start;
        let _ = self.parse_optional_generics()?;
        let first_ty = self.skip_type_annotation()?;
        let (trait_sym, self_ty) = if self.peek().kind == TokenKind::KwFor {
            self.bump();
            let target = self.skip_type_annotation()?;
            (first_ty.0, target.0)
        } else {
            (u32::MAX, first_ty.0)
        };
        self.expect(TokenKind::LBrace, "expected `{` in impl block")?;
        let mut methods = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            if self.peek().kind == TokenKind::KwPub {
                self.bump();
            }
            methods.push(self.parse_fn_def()?);
        }
        let end = self
            .expect(TokenKind::RBrace, "expected `}` closing impl")?
            .span
            .end;
        let list_start = self.store.node_lists.len() as u32;
        self.store.node_lists.extend_from_slice(&methods);
        Ok(self.store.push_node(
            NodeKind::ImplBlock,
            methods.len() as u8,
            trait_sym,
            self_ty,
            list_start,
            Span { start, end },
        ))
    }

    fn parse_mod_def(&mut self, is_pub: u8) -> Result<NodeId, ParseError> {
        let start = self.expect(TokenKind::KwMod, "expected `mod`")?.span.start;
        let (name, _) = self.expect_ident("expected module name")?;
        if self.peek().kind == TokenKind::Semi {
            let end = self.bump().span.end;
            return Ok(self.store.push_node(
                NodeKind::ModDef,
                is_pub,
                name.0,
                u32::MAX,
                0,
                Span { start, end },
            ));
        }
        self.expect(TokenKind::LBrace, "expected `{` opening inline module")?;
        let inner = self.parse_module_items()?;
        let end = self
            .expect(TokenKind::RBrace, "expected `}` closing inline module")?
            .span
            .end;
        Ok(self.store.push_node(
            NodeKind::ModDef,
            is_pub,
            name.0,
            inner.0,
            0,
            Span { start, end },
        ))
    }

    fn parse_use_decl(&mut self, is_pub: u8) -> Result<NodeId, ParseError> {
        let start = self.expect(TokenKind::KwUse, "expected `use`")?.span.start;
        let path_start = self.store.path_pool.len() as u32;
        let mut is_glob = 0u8;
        loop {
            if self.peek().kind == TokenKind::Star {
                self.bump();
                is_glob = 2u8;
                break;
            }
            let (seg, _) = self.expect_ident("expected path segment in `use`")?;
            self.store.path_pool.push(seg);
            if self.peek().kind == TokenKind::ColonColon {
                self.bump();
            } else {
                break;
            }
        }
        let path_len = self.store.path_pool.len() as u32 - path_start;
        let end = self
            .expect(TokenKind::Semi, "expected `;` after `use`")?
            .span
            .end;
        Ok(self.store.push_node(
            NodeKind::UseDecl,
            is_pub | is_glob,
            path_start,
            path_len,
            0,
            Span { start, end },
        ))
    }

    fn parse_macro_rules_def(&mut self) -> Result<NodeId, ParseError> {
        let start = self
            .expect(TokenKind::KwMacroRules, "expected `macro_rules`")?
            .span
            .start;
        self.expect(TokenKind::Bang, "expected `!` after `macro_rules`")?;
        let (name, _) = self.expect_ident("expected macro name")?;
        self.expect(TokenKind::LBrace, "expected `{` in `macro_rules!`")?;
        let tok_start = self.store.macro_token_pool.len() as u32;
        let mut depth = 1u32;
        let mut end = start;
        while depth > 0 && self.peek().kind != TokenKind::Eof {
            let t = self.bump();
            end = t.span.end;
            match t.kind {
                TokenKind::LBrace => {
                    depth += 1;
                    self.store.macro_token_pool.push(t);
                }
                TokenKind::RBrace => {
                    depth -= 1;
                    if depth > 0 {
                        self.store.macro_token_pool.push(t);
                    }
                }
                _ => self.store.macro_token_pool.push(t),
            }
        }
        let tok_len = self.store.macro_token_pool.len() as u32 - tok_start;
        Ok(self.store.push_node(
            NodeKind::MacroRulesDef,
            0,
            name.0,
            tok_start,
            tok_len,
            Span { start, end },
        ))
    }

    fn parse_macro_invoke(&mut self) -> Result<NodeId, ParseError> {
        let (name, span_start) = self.expect_ident("expected macro name")?;
        self.expect(TokenKind::Bang, "expected `!` in macro call")?;
        let (open, close) = match self.peek().kind {
            TokenKind::LParen => (TokenKind::LParen, TokenKind::RParen),
            TokenKind::LBracket => (TokenKind::LBracket, TokenKind::RBracket),
            TokenKind::LBrace => (TokenKind::LBrace, TokenKind::RBrace),
            _ => {
                return Err(ParseError {
                    message: "expected delimiter after `macro!`",
                    span: self.peek().span,
                });
            }
        };
        self.bump();
        let tok_start = self.store.macro_token_pool.len() as u32;
        let mut depth = 1u32;
        let mut end = span_start.end;
        while depth > 0 && self.peek().kind != TokenKind::Eof {
            let t = self.bump();
            end = t.span.end;
            if t.kind == open {
                depth += 1;
                self.store.macro_token_pool.push(t);
            } else if t.kind == close {
                depth -= 1;
                if depth > 0 {
                    self.store.macro_token_pool.push(t);
                }
            } else {
                self.store.macro_token_pool.push(t);
            }
        }
        if close != TokenKind::RBrace && self.peek().kind == TokenKind::Semi {
            end = self.bump().span.end;
        }
        let tok_len = self.store.macro_token_pool.len() as u32 - tok_start;
        Ok(self.store.push_node(
            NodeKind::MacroInvoke,
            0,
            name.0,
            tok_start,
            tok_len,
            Span {
                start: span_start.start,
                end,
            },
        ))
    }

    fn parse_fn_sig_or_def(&mut self) -> Result<NodeId, ParseError> {
        let fn_tok = self.expect(TokenKind::KwFn, "expected `fn`")?;
        let (fn_name, _) = self.expect_ident("expected function name")?;
        let _ = self.parse_optional_generics()?;
        self.expect(TokenKind::LParen, "expected `(`")?;

        let params_start = self.store.params_pool.len() as u32;
        while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
            if self.peek().kind == TokenKind::Amp {
                self.bump();
                if self.peek().kind == TokenKind::KwMut {
                    self.bump();
                }
                let (self_sym, _) = self.expect_ident("expected `self`")?;
                self.store.params_pool.push(self_sym);
            } else {
                let (param_sym, _) = self.expect_ident("expected parameter name")?;
                if self.peek().kind == TokenKind::Colon {
                    self.bump();
                    let _ = self.skip_type_annotation()?;
                }
                self.store.params_pool.push(param_sym);
            }
            if self.peek().kind == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        let params_len = (self.store.params_pool.len() as u32) - params_start;
        self.expect(TokenKind::RParen, "expected `)`")?;

        if self.peek().kind == TokenKind::Arrow {
            self.bump();
            let _ = self.skip_type_annotation()?;
        }

        if self.peek().kind == TokenKind::Semi {
            let end = self.bump().span.end;
            return Ok(self.store.push_node(
                NodeKind::FnDef,
                params_len as u8,
                fn_name.0,
                params_start,
                u32::MAX,
                Span {
                    start: fn_tok.span.start,
                    end,
                },
            ));
        }

        let body_id = self.parse_block()?;
        let end_span = self.store.spans[body_id.0 as usize].end;
        Ok(self.store.push_node(
            NodeKind::FnDef,
            params_len as u8,
            fn_name.0,
            params_start,
            body_id.0,
            Span {
                start: fn_tok.span.start,
                end: end_span,
            },
        ))
    }

    /// Parses `fn name<...>(p0: Ty, p1: Ty) -> RetTy { ... }` directly into SoA records.
    pub fn parse_fn_def(&mut self) -> Result<NodeId, ParseError> {
        self.parse_fn_sig_or_def()
    }

    pub fn parse_block(&mut self) -> Result<NodeId, ParseError> {
        let open = self.expect(TokenKind::LBrace, "expected `{`")?;
        let mut local_stmts = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            local_stmts.push(self.parse_stmt()?);
        }
        let close = self.expect(TokenKind::RBrace, "expected `}`")?;
        let list_start = self.store.node_lists.len() as u32;
        let list_len = local_stmts.len() as u32;
        self.store.node_lists.extend_from_slice(&local_stmts);
        Ok(self.store.push_node(
            NodeKind::Block,
            0,
            list_start,
            list_len,
            0,
            Span {
                start: open.span.start,
                end: close.span.end,
            },
        ))
    }

    fn parse_stmt(&mut self) -> Result<NodeId, ParseError> {
        match self.peek().kind {
            TokenKind::KwLet => {
                let start = self.bump().span.start;
                let mut is_mut = 0u8;
                if self.peek().kind == TokenKind::KwMut {
                    self.bump();
                    is_mut = 1;
                }
                let (sym, _) = self.expect_ident("expected variable name in `let`")?;
                self.expect(TokenKind::Eq, "expected `=` in `let`")?;
                let init = self.parse_expr()?;
                let semi = self.expect(TokenKind::Semi, "expected `;` after `let`")?;
                Ok(self.store.push_node(
                    NodeKind::LetStmt,
                    is_mut,
                    sym.0,
                    init.0,
                    0,
                    Span {
                        start,
                        end: semi.span.end,
                    },
                ))
            }
            TokenKind::KwReturn => {
                let start = self.bump().span.start;
                let val = self.parse_expr()?;
                let semi = self.expect(TokenKind::Semi, "expected `;` after `return`")?;
                Ok(self.store.push_node(
                    NodeKind::ReturnStmt,
                    0,
                    val.0,
                    0,
                    0,
                    Span {
                        start,
                        end: semi.span.end,
                    },
                ))
            }
            TokenKind::KwIf => self.parse_if_expr(),
            _ => {
                let expr = self.parse_expr()?;
                if self.peek().kind == TokenKind::Semi {
                    self.bump();
                }
                Ok(expr)
            }
        }
    }

    fn parse_if_expr(&mut self) -> Result<NodeId, ParseError> {
        let start = self.expect(TokenKind::KwIf, "expected `if`")?.span.start;
        let cond = self.parse_expr()?;
        let then_blk = self.parse_block()?;
        let mut else_id = u32::MAX;
        let mut end = self.store.spans[then_blk.0 as usize].end;
        if self.peek().kind == TokenKind::KwElse {
            self.bump();
            let e_blk = self.parse_block()?;
            end = self.store.spans[e_blk.0 as usize].end;
            else_id = e_blk.0;
        }
        Ok(self.store.push_node(
            NodeKind::IfExpr,
            0,
            cond.0,
            then_blk.0,
            else_id,
            Span { start, end },
        ))
    }

    pub fn parse_expr(&mut self) -> Result<NodeId, ParseError> {
        let mut left = self.parse_add_sub()?;
        while self.peek().kind == TokenKind::EqEq {
            self.bump();
            let right = self.parse_add_sub()?;
            let span = Span {
                start: self.store.spans[left.0 as usize].start,
                end: self.store.spans[right.0 as usize].end,
            };
            left = self
                .store
                .push_node(NodeKind::EqEq, 0, left.0, right.0, 0, span);
        }
        Ok(left)
    }

    fn parse_add_sub(&mut self) -> Result<NodeId, ParseError> {
        let mut left = self.parse_unary()?;
        loop {
            let kind = match self.peek().kind {
                TokenKind::Plus => NodeKind::Add,
                TokenKind::Minus => NodeKind::Sub,
                _ => break,
            };
            self.bump();
            let right = self.parse_unary()?;
            let span = Span {
                start: self.store.spans[left.0 as usize].start,
                end: self.store.spans[right.0 as usize].end,
            };
            left = self.store.push_node(kind, 0, left.0, right.0, 0, span);
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<NodeId, ParseError> {
        if self.peek().kind == TokenKind::Star {
            let start = self.bump().span.start;
            let inner = self.parse_unary()?;
            let end = self.store.spans[inner.0 as usize].end;
            return Ok(self.store.push_node(
                NodeKind::Deref,
                0,
                inner.0,
                0,
                0,
                Span { start, end },
            ));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<NodeId, ParseError> {
        let tok = self.peek();
        match tok.kind {
            TokenKind::IntLit(v) => {
                self.bump();
                let pool_idx = self.store.int_pool.len() as u32;
                self.store.int_pool.push(v);
                Ok(self
                    .store
                    .push_node(NodeKind::IntLit, 0, pool_idx, 0, 0, tok.span))
            }
            TokenKind::Ident(sym) => {
                self.bump();
                Ok(self
                    .store
                    .push_node(NodeKind::VarRef, 0, sym.0, 0, 0, tok.span))
            }
            TokenKind::KwBox => {
                let start = self.bump().span.start;
                self.expect(TokenKind::LParen, "expected `(` after `Box`")?;
                let inner = self.parse_expr()?;
                let end = self
                    .expect(TokenKind::RParen, "expected `)` after `Box` arg")?
                    .span
                    .end;
                Ok(self.store.push_node(
                    NodeKind::BoxAlloc,
                    0,
                    inner.0,
                    0,
                    0,
                    Span { start, end },
                ))
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_expr()?;
                self.expect(TokenKind::RParen, "expected `)`")?;
                Ok(inner)
            }
            _ => Err(ParseError {
                message: "expected primary expression",
                span: tok.span,
            }),
        }
    }
}

// ============================================================================
// Set-of-Scopes Macro Hygiene Engine (Matthew Flatt Maximal-Subset Calculus)
// ============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ScopeMark(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
pub struct ScopeSetId(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct DefId(pub u32);

#[derive(Debug)]
pub struct ScopeInterner {
    marks_pool: Vec<ScopeMark>,
    offsets: Vec<(u32, u16)>,
}

impl Default for ScopeInterner {
    fn default() -> Self {
        Self::new()
    }
}

impl ScopeInterner {
    pub fn new() -> Self {
        Self {
            marks_pool: Vec::new(),
            offsets: vec![(0, 0)],
        }
    }

    pub fn empty_scope(&self) -> ScopeSetId {
        ScopeSetId(0)
    }

    pub fn marks(&self, id: ScopeSetId) -> &[ScopeMark] {
        let (start, len) = self.offsets[id.0 as usize];
        &self.marks_pool[start as usize..(start + u32::from(len)) as usize]
    }

    pub fn flip_mark(&mut self, base: ScopeSetId, mark: ScopeMark) -> ScopeSetId {
        let existing = self.marks(base);
        let mut next = Vec::with_capacity(existing.len() + 1);
        match existing.binary_search(&mark) {
            Ok(pos) => {
                next.extend_from_slice(&existing[..pos]);
                next.extend_from_slice(&existing[pos + 1..]);
            }
            Err(pos) => {
                next.extend_from_slice(&existing[..pos]);
                next.push(mark);
                next.extend_from_slice(&existing[pos..]);
            }
        }
        self.intern_sorted(&next)
    }

    pub fn intern_sorted(&mut self, sorted: &[ScopeMark]) -> ScopeSetId {
        for idx in 0..self.offsets.len() {
            let id = ScopeSetId(idx as u32);
            if self.marks(id) == sorted {
                return id;
            }
        }
        let start = self.marks_pool.len() as u32;
        let len = sorted.len() as u16;
        self.marks_pool.extend_from_slice(sorted);
        let id = ScopeSetId(self.offsets.len() as u32);
        self.offsets.push((start, len));
        id
    }

    pub fn is_subset(&self, a: ScopeSetId, b: ScopeSetId) -> bool {
        let (sa, sb) = (self.marks(a), self.marks(b));
        if sa.len() > sb.len() {
            return false;
        }
        let (mut i, mut j) = (0, 0);
        while i < sa.len() && j < sb.len() {
            if sa[i].0 == sb[j].0 {
                i += 1;
                j += 1;
            } else if sa[i].0 > sb[j].0 {
                j += 1;
            } else {
                return false;
            }
        }
        i == sa.len()
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum HygieneLookup {
    Resolved(DefId),
    Unresolved,
    Ambiguous(DefId, DefId),
}

pub fn resolve_hygienic(
    interner: &ScopeInterner,
    candidates: &[(ScopeSetId, DefId)],
    ref_scopes: ScopeSetId,
) -> HygieneLookup {
    let mut best: Option<(ScopeSetId, DefId)> = None;
    let mut challenger: Option<(ScopeSetId, DefId)> = None;

    for &(bind_scopes, def_id) in candidates {
        if !interner.is_subset(bind_scopes, ref_scopes) {
            continue;
        }
        match best {
            None => best = Some((bind_scopes, def_id)),
            Some((best_scopes, best_def)) => {
                if interner.is_subset(best_scopes, bind_scopes) {
                    best = Some((bind_scopes, def_id));
                    if let Some((chal_scopes, _)) = challenger
                        && interner.is_subset(chal_scopes, bind_scopes)
                    {
                        challenger = None;
                    }
                } else if !interner.is_subset(bind_scopes, best_scopes) && def_id != best_def {
                    challenger = Some((bind_scopes, def_id));
                }
            }
        }
    }

    match (best, challenger) {
        (None, _) => HygieneLookup::Unresolved,
        (Some((_, def)), None) => HygieneLookup::Resolved(def),
        (Some((_, d1)), Some((_, d2))) => HygieneLookup::Ambiguous(d1, d2),
    }
}

// ============================================================================
// Tarski Fixed-Point Module Glob & Item-Position Macro Namespace Solver
// ============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ModId(pub u32);

/// Monotonic join-semilattice solver resolving mutually recursive `pub use m::*;` globs and
/// item-producing `macro_rules!` invocations until deterministic namespace quiescence.
#[derive(Default, Debug)]
pub struct TarskiNamespaceLattice {
    pub exports: BTreeMap<ModId, BTreeMap<SymbolId, BTreeSet<DefId>>>,
    pub glob_edges: Vec<(ModId, ModId)>,
    pub macro_generators: Vec<(ModId, SymbolId, SymbolId, DefId)>,
}

#[derive(Debug, Eq, PartialEq)]
pub struct FixedPointSummary {
    pub iterations: u32,
    pub ambiguous_bindings: Vec<(ModId, SymbolId)>,
}

impl TarskiNamespaceLattice {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn define_export(&mut self, module: ModId, name: SymbolId, def: DefId) {
        self.exports
            .entry(module)
            .or_default()
            .entry(name)
            .or_default()
            .insert(def);
    }

    /// Registers `pub use source::*;` inside `target`.
    pub fn add_glob_import(&mut self, target: ModId, source: ModId) {
        self.glob_edges.push((target, source));
    }

    /// Registers an item-position macro invocation inside `target` that emits `(item_name, def)`
    /// once `macro_name` becomes visible in `target`.
    pub fn add_macro_item_generator(
        &mut self,
        target: ModId,
        macro_name: SymbolId,
        emitted_item: SymbolId,
        emitted_def: DefId,
    ) {
        self.macro_generators
            .push((target, macro_name, emitted_item, emitted_def));
    }

    pub fn solve_to_quiescence(&mut self, max_iters: u32) -> Result<FixedPointSummary, &'static str> {
        let mut iterations = 0u32;
        loop {
            if iterations >= max_iters {
                return Err("Namespace fixed-point exceeded iteration budget");
            }
            iterations += 1;
            let mut changed = false;

            for idx in 0..self.glob_edges.len() {
                let (dst, src) = self.glob_edges[idx];
                let snapshot: Vec<(SymbolId, Vec<DefId>)> = self
                    .exports
                    .get(&src)
                    .map(|m| {
                        m.iter()
                            .map(|(&sym, defs)| (sym, defs.iter().copied().collect()))
                            .collect()
                    })
                    .unwrap_or_default();

                let dst_map = self.exports.entry(dst).or_default();
                for (sym, defs) in snapshot {
                    let entry = dst_map.entry(sym).or_default();
                    for d in defs {
                        if entry.insert(d) {
                            changed = true;
                        }
                    }
                }
            }

            for idx in 0..self.macro_generators.len() {
                let (target, mac_sym, out_sym, out_def) = self.macro_generators[idx];
                let macro_visible = self
                    .exports
                    .get(&target)
                    .and_then(|m| m.get(&mac_sym))
                    .map(|s| s.len() == 1)
                    .unwrap_or(false);
                if macro_visible {
                    let entry = self
                        .exports
                        .entry(target)
                        .or_default()
                        .entry(out_sym)
                        .or_default();
                    if entry.insert(out_def) {
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        let mut ambiguous_bindings = Vec::new();
        for (&mod_id, table) in &self.exports {
            for (&sym, defs) in table {
                if defs.len() > 1 {
                    ambiguous_bindings.push((mod_id, sym));
                }
            }
        }
        Ok(FixedPointSummary {
            iterations,
            ambiguous_bindings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xtrn_lexer::{lex_source, SymbolInterner};

    #[test]
    fn parses_structs_enums_traits_impls_mods_and_macro_rules() {
        let src = r#"
            #[repr(C)]
            pub struct Buffer<'a, T: Copy> {
                pub ptr: &'a T,
                len: usize,
            }

            pub enum PollState<T> {
                Ready(T),
                Pending,
            }

            pub trait Compute {
                fn eval(&self, x: u64) -> u64;
            }

            impl Compute for Buffer<'a, u64> {
                fn eval(&self, x: u64) -> u64 {
                    let tmp = Box(x + 1);
                    return *tmp;
                }
            }

            pub mod nested {
                pub use super_mod::*;
                macro_rules! declare_const_fn {
                    ($id:ident) => { fn $id() -> u64 { return 42; } };
                }
                declare_const_fn!(answer);
            }
        "#;
        let mut syms = SymbolInterner::new();
        let toks = lex_source(src, &mut syms);
        let mut parser = SoaParser::new(&toks);
        let root = parser.parse_module_items().expect("clean Milestone 1 parse");
        assert_eq!(parser.store.kinds[root.0 as usize], NodeKind::ModuleRoot);
        assert!(parser.store.kinds.contains(&NodeKind::StructDef));
        assert!(parser.store.kinds.contains(&NodeKind::EnumDef));
        assert!(parser.store.kinds.contains(&NodeKind::TraitDef));
        assert!(parser.store.kinds.contains(&NodeKind::ImplBlock));
        assert!(parser.store.kinds.contains(&NodeKind::ModDef));
        assert!(parser.store.kinds.contains(&NodeKind::UseDecl));
        assert!(parser.store.kinds.contains(&NodeKind::MacroRulesDef));
        assert!(parser.store.kinds.contains(&NodeKind::MacroInvoke));
        assert_eq!(parser.store.generics_pool.len(), 3);
    }

    #[test]
    fn stress_tarski_fixed_point_resolves_cyclic_globs_and_macro_items() {
        let mut syms = SymbolInterner::new();
        let sym_a = syms.intern("TypeA");
        let sym_mac = syms.intern("gen_item");
        let sym_generated = syms.intern("GeneratedFromMacro");
        let sym_collide = syms.intern("Collide");

        let (mod_a, mod_b, mod_c) = (ModId(0), ModId(1), ModId(2));
        let mut lattice = TarskiNamespaceLattice::new();

        // Mutually recursive glob cycle: A <-> B <-> C
        lattice.define_export(mod_a, sym_a, DefId(1));
        lattice.define_export(mod_a, sym_mac, DefId(2));
        lattice.add_glob_import(mod_b, mod_a);
        lattice.add_glob_import(mod_c, mod_b);
        lattice.add_glob_import(mod_a, mod_c);

        // `mod_c` invokes `gen_item!()` imported transitively from `mod_a` via `mod_b`,
        // emitting `GeneratedFromMacro` which then flows back into `mod_a`!
        lattice.add_macro_item_generator(mod_c, sym_mac, sym_generated, DefId(99));

        // Deliberate glob collision on `Collide`
        lattice.define_export(mod_a, sym_collide, DefId(500));
        lattice.define_export(mod_b, sym_collide, DefId(501));

        let summary = lattice
            .solve_to_quiescence(32)
            .expect("converges to Tarski least fixed point");
        assert!(summary.iterations >= 3);
        assert!(lattice.exports[&mod_a][&sym_generated].contains(&DefId(99)));
        assert!(summary.ambiguous_bindings.contains(&(mod_a, sym_collide)));
    }

    #[test]
    fn stress_hygiene_nested_macro_expansions_and_ambiguity_trap() {
        let mut scopes = ScopeInterner::new();
        let caller = scopes.flip_mark(scopes.empty_scope(), ScopeMark(1));

        let mut cur = caller;
        let mut bindings = vec![(caller, DefId(100))];
        for step in 2..34 {
            cur = scopes.flip_mark(cur, ScopeMark(step));
            bindings.push((cur, DefId(100 + step)));
        }

        assert_eq!(
            resolve_hygienic(&scopes, &bindings, caller),
            HygieneLookup::Resolved(DefId(100))
        );
        assert_eq!(
            resolve_hygienic(&scopes, &bindings, cur),
            HygieneLookup::Resolved(DefId(133))
        );

        let s12 = scopes.intern_sorted(&[ScopeMark(1), ScopeMark(2)]);
        let s13 = scopes.intern_sorted(&[ScopeMark(1), ScopeMark(3)]);
        let s123 = scopes.intern_sorted(&[ScopeMark(1), ScopeMark(2), ScopeMark(3)]);
        let ambig_cands = [(s12, DefId(1)), (s13, DefId(2))];
        assert_eq!(
            resolve_hygienic(&scopes, &ambig_cands, s123),
            HygieneLookup::Ambiguous(DefId(1), DefId(2))
        );
    }
}
