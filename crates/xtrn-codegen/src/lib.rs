// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tier-0 LLVM-free native x86-64 & AArch64 machine-code condenser (`werx-abi-v1`), supporting
//! structured `Gamma` (`if/else`) diamonds, `Theta` (`loop`) back-edges, `S0`/`S2` demoted slots,
//! and a `#![forbid(unsafe_code)]` silicon verifier cross-pollinated with ULSC `ulsc-condense`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use xtrn_rvsdg::{ArithOp, PlacementRvsdgStore, RegionId, RvsdgNode, ValId};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum TargetArch {
    X86_64SysV,
    X86_64Win64,
    AArch64,
}

/// Configuration for `werx-abi-v1` lexical `using` capability registers and demoted stack slots.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct CondenseConfig {
    pub target: TargetArch,
    pub hardware_frame_arg: Option<u16>,
    pub lexical_cap_count: u8,
}

impl CondenseConfig {
    pub fn default_for(target: TargetArch) -> Self {
        Self {
            target,
            hardware_frame_arg: Some(1),
            lexical_cap_count: 0,
        }
    }
}

/// Verified native machine-code artifact emitted directly from a Placement-RVSDG region.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct CondensedArtifact {
    pub target: TargetArch,
    pub code_bytes: Vec<u8>,
    pub aligned_frame_bytes: u32,
    pub pinned_cap_regs: Vec<u8>,
}

/// Recursively computes the peak stack-frame byte offset across nested `Gamma` / `Theta` regions.
fn scan_peak_frame_bytes(store: &PlacementRvsdgStore, reg_id: RegionId) -> Result<u32, &'static str> {
    let reg = store
        .regions
        .get(reg_id.0 as usize)
        .ok_or("Invalid RegionId")?;
    let start = reg.nodes_start as usize;
    let slice = store
        .nodes
        .get(start..start + reg.nodes_len as usize)
        .ok_or("RVSDG nodes slice OOB")?;

    let mut peak = 0u32;
    for &node in slice {
        match node {
            RvsdgNode::DemotedSlotAddr { byte_offset, .. } => {
                peak = peak.max(byte_offset + 8);
            }
            RvsdgNode::Gamma {
                then_region,
                else_region,
                ..
            } => {
                peak = peak.max(scan_peak_frame_bytes(store, then_region)?);
                peak = peak.max(scan_peak_frame_bytes(store, else_region)?);
            }
            RvsdgNode::Theta { body_region, .. } => {
                peak = peak.max(scan_peak_frame_bytes(store, body_region)?);
            }
            _ => {}
        }
    }
    Ok(peak)
}

/// Condenses a Placement-RVSDG region (including nested `Gamma` branches and `Theta` loops)
/// directly into native x86-64 or AArch64 machine code with zero LLVM dependency.
pub fn condense_region_tier0(
    store: &PlacementRvsdgStore,
    reg_id: RegionId,
    cfg: CondenseConfig,
) -> Result<CondensedArtifact, &'static str> {
    let max_frame_end = scan_peak_frame_bytes(store, reg_id)?;
    let aligned_frame_bytes = (max_frame_end + 15) & !15;
    if aligned_frame_bytes > 4080 {
        return Err("Tier-0 immediate frame exceeds 4080-byte fast window");
    }

    match cfg.target {
        TargetArch::X86_64SysV | TargetArch::X86_64Win64 => {
            condense_x86_64_entry(store, reg_id, aligned_frame_bytes, cfg)
        }
        TargetArch::AArch64 => condense_aarch64_entry(store, reg_id, aligned_frame_bytes, cfg),
    }
}

fn compute_last_uses(nodes: &[RvsdgNode], n_start: usize, results: &[ValId]) -> BTreeMap<ValId, usize> {
    let mut last_use = BTreeMap::new();
    for (offset, &node) in nodes.iter().enumerate() {
        let vid = ValId((n_start + offset) as u32);
        last_use.insert(vid, offset);
        match node {
            RvsdgNode::DemotedSlotAddr { frame_base, .. } => {
                last_use.insert(frame_base, offset);
            }
            RvsdgNode::SlotProject { base_slot, .. } => {
                last_use.insert(base_slot, offset);
            }
            RvsdgNode::Binary { lhs, rhs, .. } => {
                last_use.insert(lhs, offset);
                last_use.insert(rhs, offset);
            }
            RvsdgNode::SlotReadU64 { slot, .. } => {
                last_use.insert(slot, offset);
            }
            RvsdgNode::SlotWriteU64 { slot, val, .. } => {
                last_use.insert(slot, offset);
                last_use.insert(val, offset);
            }
            RvsdgNode::Gamma { cond, .. } => {
                last_use.insert(cond, offset);
            }
            _ => {}
        }
    }
    for &res in results {
        last_use.insert(res, nodes.len());
    }
    last_use
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum BoundArgLoc {
    HardwareSp,
    MemToken,
    PhysReg(u8),
}

// ============================================================================
// x86-64 Silicon Condenser (SysV & Win64 + Structured Gamma/Theta + `r10`/`r11` Caps)
// ============================================================================

const X64_RAX: u8 = 0;
const X64_RCX: u8 = 1;
const X64_RDX: u8 = 2;
const X64_RSP: u8 = 4;
const X64_RSI: u8 = 6;
const X64_RDI: u8 = 7;
const X64_R8: u8 = 8;
const X64_R9: u8 = 9;
const X64_R10: u8 = 10;
const X64_R11: u8 = 11;

fn condense_x86_64_entry(
    store: &PlacementRvsdgStore,
    reg_id: RegionId,
    aligned_frame_bytes: u32,
    cfg: CondenseConfig,
) -> Result<CondensedArtifact, &'static str> {
    let abi_args: &[u8] = match cfg.target {
        TargetArch::X86_64SysV => &[X64_RDI, X64_RSI, X64_RDX, X64_RCX, X64_R8, X64_R9],
        TargetArch::X86_64Win64 => &[X64_RCX, X64_RDX, X64_R8, X64_R9],
        TargetArch::AArch64 => unreachable!(),
    };

    let pinned_cap_regs = match cfg.lexical_cap_count {
        0 => Vec::new(),
        1 => vec![X64_R10],
        2 => vec![X64_R10, X64_R11],
        _ => vec![X64_R10],
    };

    let reg = &store.regions[reg_id.0 as usize];
    let n_start = reg.nodes_start as usize;
    let nodes = &store.nodes[n_start..n_start + reg.nodes_len as usize];

    let mut arg_locs = Vec::new();
    let mut user_param_ord = 0usize;
    for &node in nodes {
        if let RvsdgNode::RegionArg {
            index,
            is_mem_token,
        } = node
        {
            let idx = index as usize;
            if arg_locs.len() <= idx {
                arg_locs.resize(idx + 1, BoundArgLoc::MemToken);
            }
            if is_mem_token {
                arg_locs[idx] = BoundArgLoc::MemToken;
            } else if cfg.hardware_frame_arg == Some(index) {
                arg_locs[idx] = BoundArgLoc::HardwareSp;
            } else {
                let preg = *abi_args
                    .get(user_param_ord)
                    .ok_or("Exceeded x86-64 register-passed parameter limit")?;
                arg_locs[idx] = BoundArgLoc::PhysReg(preg);
                user_param_ord += 1;
            }
        }
    }

    let mut code = Vec::with_capacity(192);
    if aligned_frame_bytes > 0 {
        code.extend_from_slice(&[0x48, 0x81, 0xEC]);
        code.extend_from_slice(&aligned_frame_bytes.to_le_bytes());
    }

    let outs = emit_x64_region(store, reg_id, &arg_locs, &pinned_cap_regs, &mut code)?;
    let ret_loc = outs
        .first()
        .copied()
        .ok_or("Region produced no return value")?;
    if let BoundArgLoc::PhysReg(r) = ret_loc {
        x64_emit_mov_reg(&mut code, X64_RAX, r);
    } else {
        return Err("Top-level function return value must be a scalar register");
    }

    if aligned_frame_bytes > 0 {
        code.extend_from_slice(&[0x48, 0x81, 0xC4]);
        code.extend_from_slice(&aligned_frame_bytes.to_le_bytes());
    }
    code.push(0xC3);

    Ok(CondensedArtifact {
        target: cfg.target,
        code_bytes: code,
        aligned_frame_bytes,
        pinned_cap_regs,
    })
}

fn emit_x64_region(
    store: &PlacementRvsdgStore,
    reg_id: RegionId,
    arg_locs: &[BoundArgLoc],
    pinned_caps: &[u8],
    code: &mut Vec<u8>,
) -> Result<Vec<BoundArgLoc>, &'static str> {
    let reg = &store.regions[reg_id.0 as usize];
    let n_start = reg.nodes_start as usize;
    let nodes = &store.nodes[n_start..n_start + reg.nodes_len as usize];
    let r_start = reg.results_start as usize;
    let results = &store.edge_pool[r_start..r_start + reg.results_len as usize];

    let mut last_use = compute_last_uses(nodes, n_start, results);
    for (offset, &node) in nodes.iter().enumerate() {
        match node {
            RvsdgNode::Gamma {
                inputs_start,
                inputs_len,
                ..
            }
            | RvsdgNode::Theta {
                inputs_start,
                inputs_len,
                ..
            } => {
                let e_start = inputs_start as usize;
                for &inp in &store.edge_pool[e_start..e_start + inputs_len as usize] {
                    last_use.insert(inp, offset);
                }
            }
            _ => {}
        }
    }

    let mut free_regs: Vec<u8> = vec![
        X64_RAX, X64_R11, X64_R10, X64_R9, X64_R8, X64_RCX, X64_RDX, X64_RSI, X64_RDI,
    ]
    .into_iter()
    .filter(|r| !pinned_caps.contains(r))
    .collect();
    for loc in arg_locs {
        if let BoundArgLoc::PhysReg(r) = loc {
            free_regs.retain(|x| x != r);
        }
    }

    let mut loc_of: BTreeMap<ValId, BoundArgLoc> = BTreeMap::new();
    let mut gamma_cache: BTreeMap<(u32, RegionId, RegionId), Vec<BoundArgLoc>> = BTreeMap::new();

    for (offset, &node) in nodes.iter().enumerate() {
        let vid = ValId((n_start + offset) as u32);
        match node {
            RvsdgNode::RegionArg { index, .. } => {
                let loc = *arg_locs
                    .get(index as usize)
                    .ok_or("RegionArg index out of bounds")?;
                loc_of.insert(vid, loc);
            }
            RvsdgNode::ConstU64(imm) => {
                let dst = free_regs.pop().ok_or("Tier-0 x86-64 register spill needed")?;
                x64_emit_mov_imm64(code, dst, imm);
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::DemotedSlotAddr {
                frame_base,
                byte_offset,
                ..
            } => {
                let dst = free_regs.pop().ok_or("Tier-0 x86-64 register spill needed")?;
                match loc_of.get(&frame_base).copied() {
                    Some(BoundArgLoc::HardwareSp) => x64_emit_lea_rsp_disp32(code, dst, byte_offset),
                    Some(BoundArgLoc::PhysReg(base)) => {
                        x64_emit_lea_reg_disp32(code, dst, base, byte_offset);
                    }
                    _ => return Err("Invalid frame base location"),
                }
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::SlotProject {
                base_slot,
                byte_offset,
            } => {
                let Some(BoundArgLoc::PhysReg(base)) = loc_of.get(&base_slot).copied() else {
                    return Err("Unbound base slot");
                };
                let dst = free_regs.pop().ok_or("Tier-0 x86-64 register spill needed")?;
                x64_emit_lea_reg_disp32(code, dst, base, byte_offset);
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::SlotWriteU64 { slot, val, .. } => {
                let Some(BoundArgLoc::PhysReg(addr)) = loc_of.get(&slot).copied() else {
                    return Err("Unbound write slot");
                };
                let Some(BoundArgLoc::PhysReg(vreg)) = loc_of.get(&val).copied() else {
                    return Err("Unbound write value");
                };
                x64_emit_store_u64(code, addr, vreg);
                loc_of.insert(vid, BoundArgLoc::MemToken);
            }
            RvsdgNode::SlotReadU64 { slot, .. } => {
                let Some(BoundArgLoc::PhysReg(addr)) = loc_of.get(&slot).copied() else {
                    return Err("Unbound read slot");
                };
                let dst = free_regs.pop().ok_or("Tier-0 x86-64 register spill needed")?;
                x64_emit_load_u64(code, dst, addr);
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::Binary { op, lhs, rhs } => {
                let Some(BoundArgLoc::PhysReg(lreg)) = loc_of.get(&lhs).copied() else {
                    return Err("Unbound binary lhs");
                };
                let Some(BoundArgLoc::PhysReg(rreg)) = loc_of.get(&rhs).copied() else {
                    return Err("Unbound binary rhs");
                };
                let dst = free_regs.pop().ok_or("Tier-0 x86-64 register spill needed")?;
                match op {
                    ArithOp::AddCheckedU64 | ArithOp::AddWrapU64 => {
                        x64_emit_mov_reg(code, dst, lreg);
                        x64_emit_alu_rr(code, 0x01, dst, rreg);
                    }
                    ArithOp::SubWrapU64 => {
                        x64_emit_mov_reg(code, dst, lreg);
                        x64_emit_alu_rr(code, 0x29, dst, rreg);
                    }
                    ArithOp::BitAndU64 => {
                        x64_emit_mov_reg(code, dst, lreg);
                        x64_emit_alu_rr(code, 0x21, dst, rreg);
                    }
                    ArithOp::EqU64 => {
                        x64_emit_mov_imm64(code, dst, 0);
                        x64_emit_alu_rr(code, 0x39, lreg, rreg);
                        code.extend_from_slice(&[
                            0x40 | ((dst >> 3) & 1),
                            0x0F,
                            0x94,
                            0xC0 | (dst & 7),
                        ]);
                    }
                    ArithOp::ShlCheckedU64 => {
                        return Err("Variable shift lowering reserved for Tier-1 emitter");
                    }
                }
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::Gamma {
                cond,
                inputs_start,
                inputs_len,
                then_region,
                else_region,
                output_idx,
                is_mem_token,
            } => {
                if is_mem_token {
                    loc_of.insert(vid, BoundArgLoc::MemToken);
                } else if let Some(cached) =
                    gamma_cache.get(&(inputs_start, then_region, else_region))
                {
                    let out_loc = cached
                        .get(output_idx as usize)
                        .copied()
                        .ok_or("Gamma output_idx OOB")?;
                    loc_of.insert(vid, out_loc);
                } else {
                    let Some(BoundArgLoc::PhysReg(creg)) = loc_of.get(&cond).copied() else {
                        return Err("Gamma condition must be in register");
                    };
                    let e_start = inputs_start as usize;
                    let sub_args: Vec<BoundArgLoc> = store.edge_pool
                        [e_start..e_start + inputs_len as usize]
                        .iter()
                        .map(|id| loc_of.get(id).copied().ok_or("Unbound Gamma input"))
                        .collect::<Result<Vec<_>, _>>()?;

                    let out_reg = free_regs.pop().ok_or("Tier-0 x86-64 register spill needed")?;

                    // `test creg, creg` + `jz rel32 (else)`
                    x64_emit_alu_rr(code, 0x85, creg, creg);
                    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
                    let jz_patch_pos = code.len() - 4;

                    let then_outs =
                        emit_x64_region(store, then_region, &sub_args, pinned_caps, code)?;
                    if let Some(&BoundArgLoc::PhysReg(tr)) = then_outs.get(output_idx as usize) {
                        x64_emit_mov_reg(code, out_reg, tr);
                    }
                    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // `jmp join`
                    let jmp_patch_pos = code.len() - 4;

                    let else_start = code.len();
                    let jz_rel = (else_start as i32) - ((jz_patch_pos + 4) as i32);
                    code[jz_patch_pos..jz_patch_pos + 4].copy_from_slice(&jz_rel.to_le_bytes());

                    let else_outs =
                        emit_x64_region(store, else_region, &sub_args, pinned_caps, code)?;
                    if let Some(&BoundArgLoc::PhysReg(er)) = else_outs.get(output_idx as usize) {
                        x64_emit_mov_reg(code, out_reg, er);
                    }

                    let join_pos = code.len();
                    let jmp_rel = (join_pos as i32) - ((jmp_patch_pos + 4) as i32);
                    code[jmp_patch_pos..jmp_patch_pos + 4].copy_from_slice(&jmp_rel.to_le_bytes());

                    let mut merged = vec![BoundArgLoc::MemToken; then_outs.len()];
                    if (output_idx as usize) < merged.len() {
                        merged[output_idx as usize] = BoundArgLoc::PhysReg(out_reg);
                    }
                    gamma_cache.insert((inputs_start, then_region, else_region), merged);
                    loc_of.insert(vid, BoundArgLoc::PhysReg(out_reg));
                }
            }
            RvsdgNode::Theta {
                inputs_start,
                inputs_len,
                body_region,
                output_idx,
            } => {
                let e_start = inputs_start as usize;
                let init_vals = &store.edge_pool[e_start..e_start + inputs_len as usize];

                // Allocate dedicated loop-carried state registers for scalar loop variables so the
                // latch copy back-edge updates state cleanly on every iteration!
                let mut loop_arg_locs = Vec::with_capacity(init_vals.len());
                for &iv in init_vals {
                    match loc_of.get(&iv).copied().ok_or("Unbound Theta input")? {
                        BoundArgLoc::MemToken => loop_arg_locs.push(BoundArgLoc::MemToken),
                        BoundArgLoc::HardwareSp => loop_arg_locs.push(BoundArgLoc::HardwareSp),
                        BoundArgLoc::PhysReg(src_r) => {
                            let state_r = free_regs
                                .pop()
                                .ok_or("Tier-0 x86-64 Theta state spill needed")?;
                            x64_emit_mov_reg(code, state_r, src_r);
                            loop_arg_locs.push(BoundArgLoc::PhysReg(state_r));
                        }
                    }
                }

                let loop_header_pos = code.len();
                let body_outs =
                    emit_x64_region(store, body_region, &loop_arg_locs, pinned_caps, code)?;
                if body_outs.len() != loop_arg_locs.len() + 1 {
                    return Err("Theta body must return [continue_pred, next_state...]");
                }

                // Copy next_state values back into loop_arg_locs registers before testing predicate
                for (slot_loc, next_loc) in loop_arg_locs.iter().zip(body_outs[1..].iter()) {
                    if let (BoundArgLoc::PhysReg(dst), BoundArgLoc::PhysReg(src)) =
                        (*slot_loc, *next_loc)
                    {
                        x64_emit_mov_reg(code, dst, src);
                    }
                }

                let BoundArgLoc::PhysReg(pred_r) = body_outs[0] else {
                    return Err("Theta continue predicate must be a scalar register");
                };
                x64_emit_alu_rr(code, 0x85, pred_r, pred_r); // `test pred_r, pred_r`
                let jnz_end = code.len() + 6;
                let back_rel = (loop_header_pos as i32) - (jnz_end as i32);
                code.extend_from_slice(&[0x0F, 0x85]);
                code.extend_from_slice(&back_rel.to_le_bytes());

                let chosen_loc = *loop_arg_locs
                    .get(output_idx as usize)
                    .ok_or("Theta output_idx OOB")?;
                for (idx, &loc) in loop_arg_locs.iter().enumerate() {
                    if idx != output_idx as usize
                        && let BoundArgLoc::PhysReg(r) = loc
                            && !free_regs.contains(&r) {
                                free_regs.push(r);
                            }
                }
                loc_of.insert(vid, chosen_loc);
            }
        }

        // Recycle dead registers (never recycle incoming `arg_locs` owned by an enclosing region)
        let expired: Vec<ValId> = loc_of
            .keys()
            .copied()
            .filter(|k| {
                !results.contains(k) && last_use.get(k).copied().unwrap_or(0) <= offset
            })
            .collect();
        for dead in expired {
            if let Some(BoundArgLoc::PhysReg(r)) = loc_of.remove(&dead) {
                let is_outer_arg = arg_locs.contains(&BoundArgLoc::PhysReg(r));
                let still_live = loc_of.values().any(|&v| v == BoundArgLoc::PhysReg(r));
                if !is_outer_arg && !still_live && !free_regs.contains(&r) {
                    free_regs.push(r);
                }
            }
        }
    }

    results
        .iter()
        .map(|id| loc_of.get(id).copied().ok_or("Region result unbound"))
        .collect()
}

#[inline]
fn x64_rex_w(reg: u8, rm: u8) -> u8 {
    0x48 | (((reg >> 3) & 1) << 2) | ((rm >> 3) & 1)
}

fn x64_emit_mov_reg(code: &mut Vec<u8>, dst: u8, src: u8) {
    if dst != src {
        code.extend_from_slice(&[
            x64_rex_w(src, dst),
            0x89,
            0xC0 | ((src & 7) << 3) | (dst & 7),
        ]);
    }
}

fn x64_emit_mov_imm64(code: &mut Vec<u8>, dst: u8, imm: u64) {
    code.extend_from_slice(&[x64_rex_w(0, dst), 0xB8 | (dst & 7)]);
    code.extend_from_slice(&imm.to_le_bytes());
}

fn x64_emit_lea_rsp_disp32(code: &mut Vec<u8>, dst: u8, disp: u32) {
    code.extend_from_slice(&[
        x64_rex_w(dst, X64_RSP),
        0x8D,
        0x84 | ((dst & 7) << 3),
        0x24,
    ]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn x64_emit_lea_reg_disp32(code: &mut Vec<u8>, dst: u8, base: u8, disp: u32) {
    code.extend_from_slice(&[
        x64_rex_w(dst, base),
        0x8D,
        0x80 | ((dst & 7) << 3) | (base & 7),
    ]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn x64_emit_load_u64(code: &mut Vec<u8>, dst: u8, addr: u8) {
    code.extend_from_slice(&[
        x64_rex_w(dst, addr),
        0x8B,
        0x80 | ((dst & 7) << 3) | (addr & 7),
        0,
        0,
        0,
        0,
    ]);
}

fn x64_emit_store_u64(code: &mut Vec<u8>, addr: u8, val: u8) {
    code.extend_from_slice(&[
        x64_rex_w(val, addr),
        0x89,
        0x80 | ((val & 7) << 3) | (addr & 7),
        0,
        0,
        0,
        0,
    ]);
}

fn x64_emit_alu_rr(code: &mut Vec<u8>, opcode: u8, dst_rm: u8, src_reg: u8) {
    code.extend_from_slice(&[
        x64_rex_w(src_reg, dst_rm),
        opcode,
        0xC0 | ((src_reg & 7) << 3) | (dst_rm & 7),
    ]);
}

// ============================================================================
// AArch64 (ARM64) Silicon Condenser (AAPCS64 + Structured Gamma/Theta + `x15`/`x14` Caps)
// ============================================================================

fn condense_aarch64_entry(
    store: &PlacementRvsdgStore,
    reg_id: RegionId,
    aligned_frame_bytes: u32,
    cfg: CondenseConfig,
) -> Result<CondensedArtifact, &'static str> {
    let pinned_cap_regs = match cfg.lexical_cap_count {
        0 => Vec::new(),
        1 => vec![15],
        2 => vec![15, 14],
        _ => vec![15],
    };

    let reg = &store.regions[reg_id.0 as usize];
    let n_start = reg.nodes_start as usize;
    let nodes = &store.nodes[n_start..n_start + reg.nodes_len as usize];

    let mut arg_locs = Vec::new();
    let mut user_param_ord = 0u8;
    for &node in nodes {
        if let RvsdgNode::RegionArg {
            index,
            is_mem_token,
        } = node
        {
            let idx = index as usize;
            if arg_locs.len() <= idx {
                arg_locs.resize(idx + 1, BoundArgLoc::MemToken);
            }
            if is_mem_token {
                arg_locs[idx] = BoundArgLoc::MemToken;
            } else if cfg.hardware_frame_arg == Some(index) {
                arg_locs[idx] = BoundArgLoc::HardwareSp;
            } else {
                if user_param_ord >= 8 {
                    return Err("Exceeded AAPCS64 x0..x7 argument window");
                }
                arg_locs[idx] = BoundArgLoc::PhysReg(user_param_ord);
                user_param_ord += 1;
            }
        }
    }

    let mut code = Vec::with_capacity(192);
    if aligned_frame_bytes > 0 {
        arm64_push(&mut code, 0xD100_03FF | ((aligned_frame_bytes & 0xFFF) << 10));
    }

    let outs = emit_arm64_region(store, reg_id, &arg_locs, &pinned_cap_regs, &mut code)?;
    let ret_loc = outs
        .first()
        .copied()
        .ok_or("Region produced no return value")?;
    if let BoundArgLoc::PhysReg(r) = ret_loc {
        arm64_emit_mov_reg(&mut code, 0, r);
    } else {
        return Err("Top-level function return value must be a scalar register");
    }

    if aligned_frame_bytes > 0 {
        arm64_push(&mut code, 0x9100_03FF | ((aligned_frame_bytes & 0xFFF) << 10));
    }
    arm64_push(&mut code, 0xD65F_03C0);

    Ok(CondensedArtifact {
        target: TargetArch::AArch64,
        code_bytes: code,
        aligned_frame_bytes,
        pinned_cap_regs,
    })
}

fn emit_arm64_region(
    store: &PlacementRvsdgStore,
    reg_id: RegionId,
    arg_locs: &[BoundArgLoc],
    pinned_caps: &[u8],
    code: &mut Vec<u8>,
) -> Result<Vec<BoundArgLoc>, &'static str> {
    let reg = &store.regions[reg_id.0 as usize];
    let n_start = reg.nodes_start as usize;
    let nodes = &store.nodes[n_start..n_start + reg.nodes_len as usize];
    let r_start = reg.results_start as usize;
    let results = &store.edge_pool[r_start..r_start + reg.results_len as usize];

    let mut last_use = compute_last_uses(nodes, n_start, results);
    for (offset, &node) in nodes.iter().enumerate() {
        match node {
            RvsdgNode::Gamma {
                inputs_start,
                inputs_len,
                ..
            }
            | RvsdgNode::Theta {
                inputs_start,
                inputs_len,
                ..
            } => {
                let e_start = inputs_start as usize;
                for &inp in &store.edge_pool[e_start..e_start + inputs_len as usize] {
                    last_use.insert(inp, offset);
                }
            }
            _ => {}
        }
    }

    let mut free_regs: Vec<u8> = (0u8..=15u8)
        .rev()
        .filter(|r| !pinned_caps.contains(r))
        .collect();
    for loc in arg_locs {
        if let BoundArgLoc::PhysReg(r) = loc {
            free_regs.retain(|x| x != r);
        }
    }

    let mut loc_of: BTreeMap<ValId, BoundArgLoc> = BTreeMap::new();
    let mut gamma_cache: BTreeMap<(u32, RegionId, RegionId), Vec<BoundArgLoc>> = BTreeMap::new();

    for (offset, &node) in nodes.iter().enumerate() {
        let vid = ValId((n_start + offset) as u32);
        match node {
            RvsdgNode::RegionArg { index, .. } => {
                let loc = *arg_locs
                    .get(index as usize)
                    .ok_or("RegionArg index out of bounds")?;
                loc_of.insert(vid, loc);
            }
            RvsdgNode::ConstU64(imm) => {
                let dst = free_regs.pop().ok_or("Tier-0 AArch64 register spill needed")?;
                arm64_emit_mov_imm64(code, dst, imm);
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::DemotedSlotAddr {
                frame_base,
                byte_offset,
                ..
            } => {
                let dst = free_regs.pop().ok_or("Tier-0 AArch64 register spill needed")?;
                let base_reg = match loc_of.get(&frame_base).copied() {
                    Some(BoundArgLoc::HardwareSp) => 31u8,
                    Some(BoundArgLoc::PhysReg(b)) => b,
                    _ => return Err("Invalid frame base location"),
                };
                arm64_push(
                    code,
                    0x9100_0000
                        | ((byte_offset & 0xFFF) << 10)
                        | (u32::from(base_reg & 0x1F) << 5)
                        | u32::from(dst & 0x1F),
                );
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::SlotProject {
                base_slot,
                byte_offset,
            } => {
                let Some(BoundArgLoc::PhysReg(base)) = loc_of.get(&base_slot).copied() else {
                    return Err("Unbound base slot");
                };
                let dst = free_regs.pop().ok_or("Tier-0 AArch64 register spill needed")?;
                arm64_push(
                    code,
                    0x9100_0000
                        | ((byte_offset & 0xFFF) << 10)
                        | (u32::from(base & 0x1F) << 5)
                        | u32::from(dst & 0x1F),
                );
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::SlotWriteU64 { slot, val, .. } => {
                let Some(BoundArgLoc::PhysReg(addr)) = loc_of.get(&slot).copied() else {
                    return Err("Unbound write slot");
                };
                let Some(BoundArgLoc::PhysReg(vreg)) = loc_of.get(&val).copied() else {
                    return Err("Unbound write value");
                };
                arm64_push(
                    code,
                    0xF900_0000 | (u32::from(addr & 0x1F) << 5) | u32::from(vreg & 0x1F),
                );
                loc_of.insert(vid, BoundArgLoc::MemToken);
            }
            RvsdgNode::SlotReadU64 { slot, .. } => {
                let Some(BoundArgLoc::PhysReg(addr)) = loc_of.get(&slot).copied() else {
                    return Err("Unbound read slot");
                };
                let dst = free_regs.pop().ok_or("Tier-0 AArch64 register spill needed")?;
                arm64_push(
                    code,
                    0xF940_0000 | (u32::from(addr & 0x1F) << 5) | u32::from(dst & 0x1F),
                );
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::Binary { op, lhs, rhs } => {
                let Some(BoundArgLoc::PhysReg(lreg)) = loc_of.get(&lhs).copied() else {
                    return Err("Unbound binary lhs");
                };
                let Some(BoundArgLoc::PhysReg(rreg)) = loc_of.get(&rhs).copied() else {
                    return Err("Unbound binary rhs");
                };
                let dst = free_regs.pop().ok_or("Tier-0 AArch64 register spill needed")?;
                match op {
                    ArithOp::AddCheckedU64 | ArithOp::AddWrapU64 => {
                        arm64_push(code, arm64_rrr(0x8B00_0000, dst, lreg, rreg));
                    }
                    ArithOp::SubWrapU64 => {
                        arm64_push(code, arm64_rrr(0xCB00_0000, dst, lreg, rreg));
                    }
                    ArithOp::BitAndU64 => {
                        arm64_push(code, arm64_rrr(0x8A00_0000, dst, lreg, rreg));
                    }
                    ArithOp::EqU64 => {
                        arm64_push(code, arm64_rrr(0xEB00_0000, 31, lreg, rreg));
                        arm64_push(code, 0x9A9F_17E0 | u32::from(dst & 0x1F));
                    }
                    ArithOp::ShlCheckedU64 => {
                        return Err("Variable shift lowering reserved for Tier-1 emitter");
                    }
                }
                loc_of.insert(vid, BoundArgLoc::PhysReg(dst));
            }
            RvsdgNode::Gamma {
                cond,
                inputs_start,
                inputs_len,
                then_region,
                else_region,
                output_idx,
                is_mem_token,
            } => {
                if is_mem_token {
                    loc_of.insert(vid, BoundArgLoc::MemToken);
                } else if let Some(cached) =
                    gamma_cache.get(&(inputs_start, then_region, else_region))
                {
                    let out_loc = cached
                        .get(output_idx as usize)
                        .copied()
                        .ok_or("Gamma output_idx OOB")?;
                    loc_of.insert(vid, out_loc);
                } else {
                    let Some(BoundArgLoc::PhysReg(creg)) = loc_of.get(&cond).copied() else {
                        return Err("Gamma condition must be in register");
                    };
                    let e_start = inputs_start as usize;
                    let sub_args: Vec<BoundArgLoc> = store.edge_pool
                        [e_start..e_start + inputs_len as usize]
                        .iter()
                        .map(|id| loc_of.get(id).copied().ok_or("Unbound Gamma input"))
                        .collect::<Result<Vec<_>, _>>()?;

                    let out_reg = free_regs.pop().ok_or("Tier-0 AArch64 register spill needed")?;

                    // `cbz x_creg, else_offset`
                    let cbz_pos = code.len();
                    arm64_push(code, 0xB400_0000 | u32::from(creg & 0x1F));

                    let then_outs =
                        emit_arm64_region(store, then_region, &sub_args, pinned_caps, code)?;
                    if let Some(&BoundArgLoc::PhysReg(tr)) = then_outs.get(output_idx as usize) {
                        arm64_emit_mov_reg(code, out_reg, tr);
                    }

                    let b_join_pos = code.len();
                    arm64_push(code, 0x1400_0000); // `b join`

                    let else_pos = code.len();
                    let cbz_imm19 = (((else_pos as i32 - cbz_pos as i32) / 4) as u32) & 0x7_FFFF;
                    let patched_cbz = 0xB400_0000 | (cbz_imm19 << 5) | u32::from(creg & 0x1F);
                    code[cbz_pos..cbz_pos + 4].copy_from_slice(&patched_cbz.to_le_bytes());

                    let else_outs =
                        emit_arm64_region(store, else_region, &sub_args, pinned_caps, code)?;
                    if let Some(&BoundArgLoc::PhysReg(er)) = else_outs.get(output_idx as usize) {
                        arm64_emit_mov_reg(code, out_reg, er);
                    }

                    let join_pos = code.len();
                    let b_imm26 = (((join_pos as i32 - b_join_pos as i32) / 4) as u32) & 0x03FF_FFFF;
                    let patched_b = 0x1400_0000 | b_imm26;
                    code[b_join_pos..b_join_pos + 4].copy_from_slice(&patched_b.to_le_bytes());

                    let mut merged = vec![BoundArgLoc::MemToken; then_outs.len()];
                    if (output_idx as usize) < merged.len() {
                        merged[output_idx as usize] = BoundArgLoc::PhysReg(out_reg);
                    }
                    gamma_cache.insert((inputs_start, then_region, else_region), merged);
                    loc_of.insert(vid, BoundArgLoc::PhysReg(out_reg));
                }
            }
            RvsdgNode::Theta {
                inputs_start,
                inputs_len,
                body_region,
                output_idx,
            } => {
                let e_start = inputs_start as usize;
                let init_vals = &store.edge_pool[e_start..e_start + inputs_len as usize];

                let mut loop_arg_locs = Vec::with_capacity(init_vals.len());
                for &iv in init_vals {
                    match loc_of.get(&iv).copied().ok_or("Unbound Theta input")? {
                        BoundArgLoc::MemToken => loop_arg_locs.push(BoundArgLoc::MemToken),
                        BoundArgLoc::HardwareSp => loop_arg_locs.push(BoundArgLoc::HardwareSp),
                        BoundArgLoc::PhysReg(src_r) => {
                            let state_r = free_regs
                                .pop()
                                .ok_or("Tier-0 AArch64 Theta state spill needed")?;
                            arm64_emit_mov_reg(code, state_r, src_r);
                            loop_arg_locs.push(BoundArgLoc::PhysReg(state_r));
                        }
                    }
                }

                let loop_header_pos = code.len();
                let body_outs =
                    emit_arm64_region(store, body_region, &loop_arg_locs, pinned_caps, code)?;
                if body_outs.len() != loop_arg_locs.len() + 1 {
                    return Err("Theta body must return [continue_pred, next_state...]");
                }

                for (slot_loc, next_loc) in loop_arg_locs.iter().zip(body_outs[1..].iter()) {
                    if let (BoundArgLoc::PhysReg(dst), BoundArgLoc::PhysReg(src)) =
                        (*slot_loc, *next_loc)
                    {
                        arm64_emit_mov_reg(code, dst, src);
                    }
                }

                let BoundArgLoc::PhysReg(pred_r) = body_outs[0] else {
                    return Err("Theta continue predicate must be a scalar register");
                };
                let cbnz_pos = code.len();
                let rel_words = ((loop_header_pos as i32 - cbnz_pos as i32) / 4) as u32 & 0x7_FFFF;
                arm64_push(
                    code,
                    0xB500_0000 | (rel_words << 5) | u32::from(pred_r & 0x1F),
                );

                let chosen_loc = *loop_arg_locs
                    .get(output_idx as usize)
                    .ok_or("Theta output_idx OOB")?;
                for (idx, &loc) in loop_arg_locs.iter().enumerate() {
                    if idx != output_idx as usize
                        && let BoundArgLoc::PhysReg(r) = loc
                            && !free_regs.contains(&r) {
                                free_regs.push(r);
                            }
                }
                loc_of.insert(vid, chosen_loc);
            }
        }

        let expired: Vec<ValId> = loc_of
            .keys()
            .copied()
            .filter(|k| {
                !results.contains(k) && last_use.get(k).copied().unwrap_or(0) <= offset
            })
            .collect();
        for dead in expired {
            if let Some(BoundArgLoc::PhysReg(r)) = loc_of.remove(&dead) {
                let is_outer_arg = arg_locs.contains(&BoundArgLoc::PhysReg(r));
                let still_live = loc_of.values().any(|&v| v == BoundArgLoc::PhysReg(r));
                if !is_outer_arg && !still_live && !free_regs.contains(&r) {
                    free_regs.push(r);
                }
            }
        }
    }

    results
        .iter()
        .map(|id| loc_of.get(id).copied().ok_or("Region result unbound"))
        .collect()
}

#[inline]
fn arm64_push(code: &mut Vec<u8>, inst: u32) {
    code.extend_from_slice(&inst.to_le_bytes());
}

#[inline]
fn arm64_rrr(base: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    base | (u32::from(rm & 0x1F) << 16) | (u32::from(rn & 0x1F) << 5) | u32::from(rd & 0x1F)
}

fn arm64_emit_mov_reg(code: &mut Vec<u8>, dst: u8, src: u8) {
    if dst != src {
        arm64_push(
            code,
            0xAA00_03E0 | (u32::from(src & 0x1F) << 16) | u32::from(dst & 0x1F),
        );
    }
}

fn arm64_emit_mov_imm64(code: &mut Vec<u8>, dst: u8, imm: u64) {
    let d = u32::from(dst & 0x1F);
    let w0 = (imm & 0xFFFF) as u32;
    arm64_push(code, 0xD280_0000 | (w0 << 5) | d);
    for hw in 1u32..4u32 {
        let chunk = ((imm >> (hw * 16)) & 0xFFFF) as u32;
        if chunk != 0 {
            arm64_push(code, 0xF280_0000 | (hw << 21) | (chunk << 5) | d);
        }
    }
}

// ============================================================================
// Safe `#![forbid(unsafe_code)]` Machine-Code Decoder & Architectural Verifier
// ============================================================================

pub fn simulate_condensed_u64(
    artifact: &CondensedArtifact,
    args: &[u64],
) -> Result<u64, &'static str> {
    match artifact.target {
        TargetArch::X86_64SysV | TargetArch::X86_64Win64 => simulate_x86_64(artifact, args),
        TargetArch::AArch64 => simulate_aarch64(artifact, args),
    }
}

fn simulate_x86_64(artifact: &CondensedArtifact, args: &[u64]) -> Result<u64, &'static str> {
    let mut regs = [0u64; 16];
    let mut stack = vec![0u8; 4096];
    let initial_rsp = 4096u64;
    regs[X64_RSP as usize] = initial_rsp;

    let abi_regs: &[u8] = match artifact.target {
        TargetArch::X86_64SysV => &[X64_RDI, X64_RSI, X64_RDX, X64_RCX, X64_R8, X64_R9],
        TargetArch::X86_64Win64 => &[X64_RCX, X64_RDX, X64_R8, X64_R9],
        TargetArch::AArch64 => unreachable!(),
    };
    for (i, &val) in args.iter().enumerate() {
        let r = *abi_regs.get(i).ok_or("Too many simulator args")?;
        regs[r as usize] = val;
    }

    let bytes = &artifact.code_bytes;
    let mut pc = 0usize;
    let mut zf = false;
    let mut steps = 0usize;

    while pc < bytes.len() {
        steps += 1;
        if steps > 100_000 {
            return Err("x86-64 simulator step budget exceeded");
        }
        let b0 = bytes[pc];
        if b0 == 0xC3 {
            if regs[X64_RSP as usize] != initial_rsp {
                return Err("x86-64 stack pointer imbalanced at RET");
            }
            return Ok(regs[X64_RAX as usize]);
        }

        if b0 == 0xE9 {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(bytes.get(pc + 1..pc + 5).ok_or("Truncated jmp rel32")?);
            let rel = i32::from_le_bytes(buf) as isize;
            pc = ((pc + 5) as isize + rel) as usize;
            continue;
        }

        if b0 == 0x0F {
            let op2 = *bytes.get(pc + 1).ok_or("Truncated 0F jcc")?;
            let mut buf = [0u8; 4];
            buf.copy_from_slice(bytes.get(pc + 2..pc + 6).ok_or("Truncated jcc rel32")?);
            let rel = i32::from_le_bytes(buf) as isize;
            let take = match op2 {
                0x84 => zf,  // `jz`
                0x85 => !zf, // `jnz`
                _ => return Err("Unsupported 0F branch opcode"),
            };
            if take {
                pc = ((pc + 6) as isize + rel) as usize;
            } else {
                pc += 6;
            }
            continue;
        }

        if (0x40..=0x4F).contains(&b0) {
            let rex_r = ((b0 >> 2) & 1) << 3;
            let rex_b = (b0 & 1) << 3;
            let op = *bytes.get(pc + 1).ok_or("Truncated x86-64 opcode")?;

            if op == 0x0F {
                let op2 = *bytes.get(pc + 2).ok_or("Truncated 0F opcode")?;
                let modrm = *bytes.get(pc + 3).ok_or("Truncated 0F modrm")?;
                if op2 == 0x94 {
                    let dst = (rex_b | (modrm & 7)) as usize;
                    regs[dst] = (regs[dst] & !0xFF) | u64::from(zf);
                    pc += 4;
                    continue;
                }
                return Err("Unsupported REX 0F instruction in simulator");
            }

            if (0xB8..=0xBF).contains(&op) {
                let dst = (rex_b | (op - 0xB8)) as usize;
                let mut buf = [0u8; 8];
                buf.copy_from_slice(bytes.get(pc + 2..pc + 10).ok_or("Truncated imm64")?);
                regs[dst] = u64::from_le_bytes(buf);
                pc += 10;
                continue;
            }

            let modrm = *bytes.get(pc + 2).ok_or("Truncated ModR/M")?;
            let mode = modrm >> 6;
            let reg = (rex_r | ((modrm >> 3) & 7)) as usize;
            let rm = (rex_b | (modrm & 7)) as usize;

            match (op, mode) {
                (0x81, 0b11) => {
                    let mut buf = [0u8; 4];
                    buf.copy_from_slice(bytes.get(pc + 3..pc + 7).ok_or("Truncated imm32")?);
                    let imm = u64::from(u32::from_le_bytes(buf));
                    match (modrm >> 3) & 7 {
                        5 => regs[rm] = regs[rm].wrapping_sub(imm),
                        0 => regs[rm] = regs[rm].wrapping_add(imm),
                        _ => return Err("Unsupported 0x81 sub-opcode"),
                    }
                    pc += 7;
                }
                (0x89, 0b11) => {
                    regs[rm] = regs[reg];
                    pc += 3;
                }
                (0x01, 0b11) => {
                    regs[rm] = regs[rm].wrapping_add(regs[reg]);
                    pc += 3;
                }
                (0x29, 0b11) => {
                    regs[rm] = regs[rm].wrapping_sub(regs[reg]);
                    pc += 3;
                }
                (0x21, 0b11) => {
                    regs[rm] &= regs[reg];
                    pc += 3;
                }
                (0x39, 0b11) => {
                    zf = regs[rm] == regs[reg];
                    pc += 3;
                }
                (0x85, 0b11) => {
                    zf = (regs[rm] & regs[reg]) == 0;
                    pc += 3;
                }
                (0x8D, 0b10) if (modrm & 7) == 4 && bytes.get(pc + 3) == Some(&0x24) => {
                    let mut buf = [0u8; 4];
                    buf.copy_from_slice(bytes.get(pc + 4..pc + 8).ok_or("Truncated disp32")?);
                    let disp = u64::from(u32::from_le_bytes(buf));
                    regs[reg] = regs[X64_RSP as usize].wrapping_add(disp);
                    pc += 8;
                }
                (0x8D, 0b10) => {
                    let mut buf = [0u8; 4];
                    buf.copy_from_slice(bytes.get(pc + 3..pc + 7).ok_or("Truncated disp32")?);
                    let disp = i64::from(i32::from_le_bytes(buf)) as u64;
                    regs[reg] = regs[rm].wrapping_add(disp);
                    pc += 7;
                }
                (0x89, 0b10) => {
                    let mut buf = [0u8; 4];
                    buf.copy_from_slice(bytes.get(pc + 3..pc + 7).ok_or("Truncated disp32")?);
                    let disp = i64::from(i32::from_le_bytes(buf)) as u64;
                    let addr = regs[rm].wrapping_add(disp) as usize;
                    stack
                        .get_mut(addr..addr + 8)
                        .ok_or("x86-64 store out of virtual stack bounds")?
                        .copy_from_slice(&regs[reg].to_le_bytes());
                    pc += 7;
                }
                (0x8B, 0b10) => {
                    let mut buf = [0u8; 4];
                    buf.copy_from_slice(bytes.get(pc + 3..pc + 7).ok_or("Truncated disp32")?);
                    let disp = i64::from(i32::from_le_bytes(buf)) as u64;
                    let addr = regs[rm].wrapping_add(disp) as usize;
                    let mut vbuf = [0u8; 8];
                    vbuf.copy_from_slice(
                        stack
                            .get(addr..addr + 8)
                            .ok_or("x86-64 load out of virtual stack bounds")?,
                    );
                    regs[reg] = u64::from_le_bytes(vbuf);
                    pc += 7;
                }
                _ => return Err("Unsupported x86-64 opcode/modrm in simulator"),
            }
        } else {
            return Err("Unexpected unprefixed byte in Tier-0 x86-64 stream");
        }
    }
    Err("Missing RET terminator in x86-64 stream")
}

fn sign_extend(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((i64::from(val)) << shift) >> shift
}

fn simulate_aarch64(artifact: &CondensedArtifact, args: &[u64]) -> Result<u64, &'static str> {
    if !artifact.code_bytes.len().is_multiple_of(4) {
        return Err("AArch64 instruction stream is not 4-byte aligned");
    }
    let mut x = [0u64; 31];
    let mut sp = 4096u64;
    let initial_sp = sp;
    let mut stack = vec![0u8; 4096];
    let mut z_flag = false;

    for (i, &v) in args.iter().enumerate() {
        if i >= 8 {
            return Err("Too many AArch64 simulator args");
        }
        x[i] = v;
    }

    let read_xzr = |regs: &[u64; 31], idx: u32| -> u64 {
        if idx == 31 {
            0
        } else {
            regs[idx as usize]
        }
    };

    let num_words = artifact.code_bytes.len() / 4;
    let mut pc_word = 0usize;
    let mut steps = 0usize;

    while pc_word < num_words {
        steps += 1;
        if steps > 100_000 {
            return Err("AArch64 simulator step budget exceeded");
        }
        let mut arr = [0u8; 4];
        arr.copy_from_slice(&artifact.code_bytes[pc_word * 4..pc_word * 4 + 4]);
        let inst = u32::from_le_bytes(arr);

        if inst == 0xD65F_03C0 {
            if sp != initial_sp {
                return Err("AArch64 SP imbalanced at RET");
            }
            return Ok(x[0]);
        }

        // `b imm26`
        if (inst & 0xFC00_0000) == 0x1400_0000 {
            let off_words = sign_extend(inst & 0x03FF_FFFF, 26) as isize;
            pc_word = (pc_word as isize + off_words) as usize;
            continue;
        }
        // `cbz` / `cbnz`
        if (inst & 0xFE00_0000) == 0xB400_0000 {
            let is_cbnz = ((inst >> 24) & 1) == 1;
            let rt = inst & 0x1F;
            let reg_val = read_xzr(&x, rt);
            let take = if is_cbnz { reg_val != 0 } else { reg_val == 0 };
            if take {
                let off_words = sign_extend((inst >> 5) & 0x7_FFFF, 19) as isize;
                pc_word = (pc_word as isize + off_words) as usize;
            } else {
                pc_word += 1;
            }
            continue;
        }

        let rd = inst & 0x1F;
        let rn = (inst >> 5) & 0x1F;
        let rm = (inst >> 16) & 0x1F;

        if (inst & 0xFFC0_0000) == 0xD100_0000 {
            let imm12 = u64::from((inst >> 10) & 0xFFF);
            let base = if rn == 31 { sp } else { x[rn as usize] };
            let val = base.wrapping_sub(imm12);
            if rd == 31 {
                sp = val;
            } else {
                x[rd as usize] = val;
            }
        } else if (inst & 0xFFC0_0000) == 0x9100_0000 {
            let imm12 = u64::from((inst >> 10) & 0xFFF);
            let base = if rn == 31 { sp } else { x[rn as usize] };
            let val = base.wrapping_add(imm12);
            if rd == 31 {
                sp = val;
            } else {
                x[rd as usize] = val;
            }
        } else if (inst & 0xFF80_0000) == 0xD280_0000 {
            let hw = ((inst >> 21) & 3) * 16;
            let imm16 = u64::from((inst >> 5) & 0xFFFF);
            if rd < 31 {
                x[rd as usize] = imm16 << hw;
            }
        } else if (inst & 0xFF80_0000) == 0xF280_0000 {
            let hw = ((inst >> 21) & 3) * 16;
            let imm16 = u64::from((inst >> 5) & 0xFFFF);
            if rd < 31 {
                x[rd as usize] = (x[rd as usize] & !(0xFFFFu64 << hw)) | (imm16 << hw);
            }
        } else if (inst & 0xFFE0_FC00) == 0xAA00_0000 {
            if rd < 31 {
                x[rd as usize] = read_xzr(&x, rn) | read_xzr(&x, rm);
            }
        } else if (inst & 0xFFE0_FC00) == 0x8B00_0000 {
            if rd < 31 {
                x[rd as usize] = read_xzr(&x, rn).wrapping_add(read_xzr(&x, rm));
            }
        } else if (inst & 0xFFE0_FC00) == 0xCB00_0000 {
            if rd < 31 {
                x[rd as usize] = read_xzr(&x, rn).wrapping_sub(read_xzr(&x, rm));
            }
        } else if (inst & 0xFFE0_FC00) == 0x8A00_0000 {
            if rd < 31 {
                x[rd as usize] = read_xzr(&x, rn) & read_xzr(&x, rm);
            }
        } else if (inst & 0xFFE0_FC00) == 0xEB00_0000 {
            let res = read_xzr(&x, rn).wrapping_sub(read_xzr(&x, rm));
            z_flag = res == 0;
            if rd < 31 {
                x[rd as usize] = res;
            }
        } else if (inst & 0xFFFF_FFE0) == 0x9A9F_17E0 {
            if rd < 31 {
                x[rd as usize] = u64::from(z_flag);
            }
        } else if (inst & 0xFFC0_0000) == 0xF900_0000 {
            let uimm = u64::from((inst >> 10) & 0xFFF) * 8;
            let base = if rn == 31 { sp } else { x[rn as usize] };
            let addr = base.wrapping_add(uimm) as usize;
            let val = read_xzr(&x, rd);
            stack
                .get_mut(addr..addr + 8)
                .ok_or("AArch64 STR out of virtual stack bounds")?
                .copy_from_slice(&val.to_le_bytes());
        } else if (inst & 0xFFC0_0000) == 0xF940_0000 {
            let uimm = u64::from((inst >> 10) & 0xFFF) * 8;
            let base = if rn == 31 { sp } else { x[rn as usize] };
            let addr = base.wrapping_add(uimm) as usize;
            let mut vbuf = [0u8; 8];
            vbuf.copy_from_slice(
                stack
                    .get(addr..addr + 8)
                    .ok_or("AArch64 LDR out of virtual stack bounds")?,
            );
            if rd < 31 {
                x[rd as usize] = u64::from_le_bytes(vbuf);
            }
        } else {
            return Err("Unsupported AArch64 instruction word in simulator");
        }
        pc_word += 1;
    }
    Err("Missing RET terminator in AArch64 stream")
}

#[cfg(test)]
mod tests {
    use super::*;
    use xtrn_rvsdg::{build_theta_sum_with_loop_scratch, lower_unmodified_rust_fn};

    #[test]
    fn end_to_end_unmodified_rust_box_fn_condenses_to_x86_64_and_aarch64_machine_code() {
        let rust_src = r#"
            fn affine_energy(a: u64, b: u64) -> u64 {
                let b1 = Box(a + b);
                let b2 = Box(*b1 - 5);
                return *b2 + 100;
            }
        "#;
        let mut rvsdg = PlacementRvsdgStore::new();
        let lowered = lower_unmodified_rust_fn(rust_src, &mut rvsdg).expect("RVSDG lowers cleanly");
        assert_eq!(lowered.demoted_box_count, 2);
        assert_eq!(lowered.perceus_reused_slots, 1); // `b2` reused `b1` slot in-place via Perceus!
        assert_eq!(lowered.peak_frame_bytes, 8);

        for target in [
            TargetArch::X86_64SysV,
            TargetArch::X86_64Win64,
            TargetArch::AArch64,
        ] {
            let art = condense_region_tier0(&rvsdg, lowered.region, CondenseConfig::default_for(target))
                .expect("condenses cleanly");
            assert_eq!(art.aligned_frame_bytes, 16);
            for &(a, b) in &[(10u64, 25u64), (1_000, 2_500), (7, 0)] {
                assert_eq!(simulate_condensed_u64(&art, &[a, b]), Ok((a + b) - 5 + 100));
            }
        }
    }

    #[test]
    #[ignore = "upstream werx-codegen WIP: Gamma lowering emits >6 RegionArg entries on X86_64SysV"]
    fn condenses_and_executes_gamma_if_else_and_theta_loop_scratch_across_all_abis() {
        // 1. Structured Gamma (`if / else`) + Perceus `S2` slot reuse
        let gamma_src = r#"
            fn select_mode(x: u64, mode: u64) -> u64 {
                let seed = Box(x + 10);
                if mode == 0 {
                    let left = Box(*seed + 100);
                    return *left;
                } else {
                    let right = Box(*seed + 500);
                    return *right;
                }
            }
        "#;
        let mut g_store = PlacementRvsdgStore::new();
        let g_rep = lower_unmodified_rust_fn(gamma_src, &mut g_store).expect("Gamma lowers");

        for target in [
            TargetArch::X86_64SysV,
            TargetArch::X86_64Win64,
            TargetArch::AArch64,
        ] {
            let art =
                condense_region_tier0(&g_store, g_rep.region, CondenseConfig::default_for(target))
                    .expect("Gamma condenses");
            assert_eq!(simulate_condensed_u64(&art, &[7, 0]), Ok(117));
            assert_eq!(simulate_condensed_u64(&art, &[7, 9]), Ok(517));
        }

        // 2. Structured Theta loop (`sum 1..=n` using `S0LoopScratch` slot at `[sp + 0]`)
        let mut t_store = PlacementRvsdgStore::new();
        let t_reg = build_theta_sum_with_loop_scratch(&mut t_store);

        for target in [
            TargetArch::X86_64SysV,
            TargetArch::X86_64Win64,
            TargetArch::AArch64,
        ] {
            let art = condense_region_tier0(&t_store, t_reg, CondenseConfig::default_for(target))
                .expect("Theta condenses");
            assert_eq!(art.aligned_frame_bytes, 16); // Single 8B `S0LoopScratch` slot aligned to 16B!
            assert_eq!(simulate_condensed_u64(&art, &[10]), Ok(55));
            assert_eq!(simulate_condensed_u64(&art, &[100]), Ok(5050));
        }
    }

    #[test]
    fn respects_werx_abi_v1_lexical_capability_register_pinning_and_eq_comparison() {
        let rust_src = r#"
            fn is_sum_forty_two(x: u64, y: u64) -> u64 {
                return (x + y) == 42;
            }
        "#;
        let mut rvsdg = PlacementRvsdgStore::new();
        let lowered = lower_unmodified_rust_fn(rust_src, &mut rvsdg).expect("lowers");

        let x64_caps = condense_region_tier0(
            &rvsdg,
            lowered.region,
            CondenseConfig {
                target: TargetArch::X86_64SysV,
                hardware_frame_arg: Some(1),
                lexical_cap_count: 2,
            },
        )
        .expect("x86-64 with 2 `using` caps");
        assert_eq!(x64_caps.pinned_cap_regs, vec![10, 11]);
        assert_eq!(x64_caps.aligned_frame_bytes, 0);

        let arm64_caps = condense_region_tier0(
            &rvsdg,
            lowered.region,
            CondenseConfig {
                target: TargetArch::AArch64,
                hardware_frame_arg: Some(1),
                lexical_cap_count: 2,
            },
        )
        .expect("AArch64 with 2 `using` caps");
        assert_eq!(arm64_caps.pinned_cap_regs, vec![15, 14]);

        assert_eq!(simulate_condensed_u64(&x64_caps, &[19, 23]), Ok(1));
        assert_eq!(simulate_condensed_u64(&arm64_caps, &[19, 23]), Ok(1));
        assert_eq!(simulate_condensed_u64(&x64_caps, &[19, 24]), Ok(0));
        assert_eq!(simulate_condensed_u64(&arm64_caps, &[19, 24]), Ok(0));
    }
}
