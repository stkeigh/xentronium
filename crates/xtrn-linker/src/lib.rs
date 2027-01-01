// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct LLVM/lld/link.exe-free PE32+ (Windows `.exe`) and ELF64 (Linux) executable synthesizer
//! with pre-reserved trampoline jump slots for sub-millisecond in-place function hot-patching.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use xtrn_codegen::{CondensedArtifact, TargetArch};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum BinaryFormat {
    Elf64,
    Pe32Plus,
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct SymbolFunction {
    pub name: String,
    pub artifact: CondensedArtifact,
    /// Extra hot-patch slack capacity reserved after `code_bytes` (rounded up to 64 bytes).
    pub hot_patch_slack: usize,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct HotPatchSlot {
    pub trampoline_file_offset: usize,
    pub body_file_offset: usize,
    pub body_capacity: usize,
    pub active_len: usize,
}

/// Self-contained, deterministic, timestamp-zero executable image with live hot-patch metadata.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct LinkedExecutable {
    pub format: BinaryFormat,
    pub target: TargetArch,
    pub entry_vaddr: u64,
    pub image_bytes: Vec<u8>,
    pub slots: BTreeMap<String, HotPatchSlot>,
}

impl LinkedExecutable {
    /// Hot-patches an existing function body in place inside `image_bytes` in O(body_len) time
    /// without relinking headers, sections, or sibling functions.
    pub fn hot_patch_function(
        &mut self,
        fn_name: &str,
        replacement: &CondensedArtifact,
    ) -> Result<(), &'static str> {
        if replacement.target != self.target {
            return Err("Replacement CondensedArtifact target ABI mismatch");
        }
        let slot = self
            .slots
            .get_mut(fn_name)
            .ok_or("Unknown symbol in hot-patch table")?;
        let new_len = replacement.code_bytes.len();
        if new_len > slot.body_capacity {
            return Err("Replacement function exceeds reserved hot-patch slot capacity");
        }

        let start = slot.body_file_offset;
        let cap_end = start + slot.body_capacity;
        let fill_byte = match self.target {
            TargetArch::X86_64SysV | TargetArch::X86_64Win64 => 0xCC, // `int3` trap pad
            TargetArch::AArch64 => 0x00,                              // `udf #0` zero word pad
        };
        self.image_bytes[start..cap_end].fill(fill_byte);
        self.image_bytes[start..start + new_len].copy_from_slice(&replacement.code_bytes);
        slot.active_len = new_len;

        // Re-verify trampoline relative jump remains valid
        let rel = (slot.body_file_offset as i32) - (slot.trampoline_file_offset as i32);
        write_trampoline_jump(
            self.target,
            &mut self.image_bytes[slot.trampoline_file_offset..],
            rel,
        )
    }
}

fn align_up(val: usize, align: usize) -> usize {
    let mask = align - 1;
    (val + mask) & !mask
}

fn write_trampoline_jump(
    target: TargetArch,
    tramp_slice: &mut [u8],
    rel_from_tramp_start: i32,
) -> Result<(), &'static str> {
    match target {
        TargetArch::X86_64SysV | TargetArch::X86_64Win64 => {
            if tramp_slice.len() < 5 {
                return Err("x86-64 trampoline slice truncated");
            }
            let disp = rel_from_tramp_start - 5;
            tramp_slice[0] = 0xE9; // `jmp rel32`
            tramp_slice[1..5].copy_from_slice(&disp.to_le_bytes());
            Ok(())
        }
        TargetArch::AArch64 => {
            if tramp_slice.len() < 4 || !(rel_from_tramp_start as usize).is_multiple_of(4) {
                return Err("AArch64 trampoline misaligned or truncated");
            }
            let words = (rel_from_tramp_start / 4) as u32 & 0x03FF_FFFF;
            let inst = 0x1400_0000 | words; // `b imm26`
            tramp_slice[..4].copy_from_slice(&inst.to_le_bytes());
            Ok(())
        }
    }
}

/// Assembles `.text` bytes containing:
/// 1. OS `_start` / `mainCRTStartup` entry stub calling `entry_symbol`'s trampoline,
/// 2. 16-byte-aligned indirection trampoline jump table (`jmp rel32` / `b imm26`),
/// 3. 64-byte-aligned hot-patchable function code slots.
fn build_text_payload(
    format: BinaryFormat,
    target: TargetArch,
    functions: &[SymbolFunction],
    entry_symbol: &str,
    text_file_base: usize,
) -> Result<(Vec<u8>, BTreeMap<String, HotPatchSlot>), &'static str> {
    if functions.is_empty() {
        return Err("Cannot synthesize executable with zero functions");
    }
    for f in functions {
        if f.artifact.target != target {
            return Err("Function target ABI does not match linker target");
        }
    }
    let entry_idx = functions
        .iter()
        .position(|f| f.name == entry_symbol)
        .ok_or("Entry symbol not found in function list")?;

    let mut text = Vec::with_capacity(1024);

    // 1. Emit OS entry stub (`_start` for Linux ELF64, `mainCRTStartup` for Windows PE32+)
    let call_patch_offset = match (format, target) {
        (BinaryFormat::Elf64, TargetArch::X86_64SysV) => {
            // `xor ebp, ebp; and rsp, -16; call rel32; mov rdi, rax; mov eax, 231; syscall`
            text.extend_from_slice(&[0x31, 0xED]); // xor ebp, ebp
            text.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
            let call_pos = text.len();
            text.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call rel32
            text.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
            text.extend_from_slice(&[0xB8, 231, 0, 0, 0]); // mov eax, 231 (SYS_exit_group)
            text.extend_from_slice(&[0x0F, 0x05]); // syscall
            call_pos
        }
        (BinaryFormat::Pe32Plus, TargetArch::X86_64Win64) => {
            // Win64 ABI requires 32B shadow space + 8B alignment:
            // `sub rsp, 40; call rel32; add rsp, 40; ret`
            text.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 40
            let call_pos = text.len();
            text.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call rel32
            text.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 40
            text.push(0xC3); // ret (returns EAX exit code to BaseThreadInitThunk)
            call_pos
        }
        (BinaryFormat::Elf64, TargetArch::AArch64) => {
            // `bl imm26; mov x8, #94 (SYS_exit_group); svc #0`
            let bl_pos = text.len();
            text.extend_from_slice(&0x9400_0000u32.to_le_bytes()); // bl imm26
            text.extend_from_slice(&0xD280_0BC8u32.to_le_bytes()); // movz x8, #94
            text.extend_from_slice(&0xD400_0001u32.to_le_bytes()); // svc #0
            bl_pos
        }
        (BinaryFormat::Pe32Plus, TargetArch::AArch64) => {
            // `stp x29, x30, [sp, #-16]!; bl imm26; ldp x29, x30, [sp], #16; ret`
            text.extend_from_slice(&0xA9BF_7BFDu32.to_le_bytes());
            let bl_pos = text.len();
            text.extend_from_slice(&0x9400_0000u32.to_le_bytes());
            text.extend_from_slice(&0xA8C1_7BFDu32.to_le_bytes());
            text.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
            bl_pos
        }
        _ => return Err("Incompatible BinaryFormat and TargetArch pair"),
    };

    let tramp_pad = align_up(text.len(), 16);
    text.resize(tramp_pad, 0x90);

    // 2. Reserve 16-byte-stride trampoline table
    let tramp_table_start = text.len();
    let tramp_stride = 16usize;
    text.resize(tramp_table_start + functions.len() * tramp_stride, 0xCC);

    // Patch entry stub `call` / `bl` to point at `entry_idx`'s trampoline
    let entry_tramp_off = tramp_table_start + entry_idx * tramp_stride;
    match target {
        TargetArch::X86_64SysV | TargetArch::X86_64Win64 => {
            let rel = (entry_tramp_off as i32) - ((call_patch_offset + 5) as i32);
            text[call_patch_offset + 1..call_patch_offset + 5].copy_from_slice(&rel.to_le_bytes());
        }
        TargetArch::AArch64 => {
            let words = (((entry_tramp_off as i32) - (call_patch_offset as i32)) / 4) as u32
                & 0x03FF_FFFF;
            let bl = 0x9400_0000 | words;
            text[call_patch_offset..call_patch_offset + 4].copy_from_slice(&bl.to_le_bytes());
        }
    }

    // 3. Lay out 64-byte-aligned function slots + wire trampolines
    let mut slots = BTreeMap::new();
    let pad_byte = if target == TargetArch::AArch64 {
        0x00
    } else {
        0xCC
    };

    for (i, func) in functions.iter().enumerate() {
        let body_off = align_up(text.len(), 64);
        text.resize(body_off, pad_byte);

        let raw_cap = func.artifact.code_bytes.len() + func.hot_patch_slack.max(64);
        let body_cap = align_up(raw_cap, 64);
        text.extend_from_slice(&func.artifact.code_bytes);
        text.resize(body_off + body_cap, pad_byte);

        let tramp_off = tramp_table_start + i * tramp_stride;
        let rel = (body_off as i32) - (tramp_off as i32);
        write_trampoline_jump(target, &mut text[tramp_off..tramp_off + tramp_stride], rel)?;

        if slots
            .insert(
                func.name.clone(),
                HotPatchSlot {
                    trampoline_file_offset: text_file_base + tramp_off,
                    body_file_offset: text_file_base + body_off,
                    body_capacity: body_cap,
                    active_len: func.artifact.code_bytes.len(),
                },
            )
            .is_some()
        {
            return Err("Duplicate function symbol name in linker unit");
        }
    }

    Ok((text, slots))
}

// ============================================================================
// Direct ELF64 (Linux x86-64 & AArch64) Deterministic Executable Synthesizer
// ============================================================================

const ELF64_BASE_VADDR: u64 = 0x0000_0000_0040_0000;
const ELF64_TEXT_OFFSET: usize = 0x1000;

pub fn synthesize_elf64_executable(
    target: TargetArch,
    functions: &[SymbolFunction],
    entry_symbol: &str,
) -> Result<LinkedExecutable, &'static str> {
    let e_machine: u16 = match target {
        TargetArch::X86_64SysV => 62, // EM_X86_64
        TargetArch::AArch64 => 183,   // EM_AARCH64
        TargetArch::X86_64Win64 => return Err("Use synthesize_pe32_plus_executable for Win64"),
    };

    let (text, slots) = build_text_payload(
        BinaryFormat::Elf64,
        target,
        functions,
        entry_symbol,
        ELF64_TEXT_OFFSET,
    )?;

    let total_file_size = ELF64_TEXT_OFFSET + text.len();
    let entry_vaddr = ELF64_BASE_VADDR + (ELF64_TEXT_OFFSET as u64);
    let mut img = Vec::with_capacity(total_file_size);

    // 64-byte ELF64 Header (`Ehdr`)
    img.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // EI_MAG
        2,    // EI_CLASS = ELFCLASS64
        1,    // EI_DATA = ELFDATA2LSB
        1,    // EI_VERSION = EV_CURRENT
        0,    // EI_OSABI = ELFOSABI_NONE (System V)
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    img.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    img.extend_from_slice(&e_machine.to_le_bytes()); // e_machine
    img.extend_from_slice(&1u32.to_le_bytes()); // e_version
    img.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    img.extend_from_slice(&64u64.to_le_bytes()); // e_phoff = 64
    img.extend_from_slice(&0u64.to_le_bytes()); // e_shoff = 0
    img.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    img.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize = 64
    img.extend_from_slice(&56u16.to_le_bytes()); // e_phentsize = 56
    img.extend_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
    img.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize = 0
    img.extend_from_slice(&0u16.to_le_bytes()); // e_shnum = 0
    img.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx = 0

    // 56-byte Program Header (`Phdr`: single `PT_LOAD` `PF_R | PF_X` mapping headers + `.text`)
    img.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    img.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R (4) | PF_X (1)
    img.extend_from_slice(&0u64.to_le_bytes()); // p_offset = 0
    img.extend_from_slice(&ELF64_BASE_VADDR.to_le_bytes()); // p_vaddr
    img.extend_from_slice(&ELF64_BASE_VADDR.to_le_bytes()); // p_paddr
    img.extend_from_slice(&(total_file_size as u64).to_le_bytes()); // p_filesz
    img.extend_from_slice(&(total_file_size as u64).to_le_bytes()); // p_memsz
    img.extend_from_slice(&0x1000u64.to_le_bytes()); // p_align = 4096

    img.resize(ELF64_TEXT_OFFSET, 0);
    img.extend_from_slice(&text);

    Ok(LinkedExecutable {
        format: BinaryFormat::Elf64,
        target,
        entry_vaddr,
        image_bytes: img,
        slots,
    })
}

pub fn verify_elf64_image(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() < ELF64_TEXT_OFFSET + 16 {
        return Err("ELF64 image smaller than page-aligned .text offset");
    }
    if &bytes[..4] != b"\x7FELF" || bytes[4] != 2 || bytes[5] != 1 {
        return Err("Invalid ELF64 magic, class, or endianness");
    }
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if e_type != 2 || !matches!(e_machine, 62 | 183) {
        return Err("Unexpected ELF64 e_type or e_machine");
    }
    let p_type = u32::from_le_bytes([bytes[64], bytes[65], bytes[66], bytes[67]]);
    if p_type != 1 {
        return Err("Missing PT_LOAD segment in ELF64 program header");
    }
    Ok(())
}

// ============================================================================
// Direct PE32+ (Windows x86-64 & ARM64 `.exe`) Deterministic Synthesizer
// ============================================================================

const PE_IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const PE_TEXT_RVA: u32 = 0x1000;
const PE_FILE_ALIGN: usize = 0x200;
const PE_TEXT_FILE_OFFSET: usize = 0x200;

pub fn synthesize_pe32_plus_executable(
    target: TargetArch,
    functions: &[SymbolFunction],
    entry_symbol: &str,
) -> Result<LinkedExecutable, &'static str> {
    let machine: u16 = match target {
        TargetArch::X86_64Win64 => 0x8664, // IMAGE_FILE_MACHINE_AMD64
        TargetArch::AArch64 => 0xAA64,     // IMAGE_FILE_MACHINE_ARM64
        TargetArch::X86_64SysV => return Err("Use X86_64Win64 target for Windows PE32+ synthesis"),
    };

    let (text, slots) = build_text_payload(
        BinaryFormat::Pe32Plus,
        target,
        functions,
        entry_symbol,
        PE_TEXT_FILE_OFFSET,
    )?;

    let raw_text_size = align_up(text.len(), PE_FILE_ALIGN);
    let virt_text_size = align_up(text.len(), 0x1000) as u32;
    let size_of_image = PE_TEXT_RVA + virt_text_size;
    let entry_vaddr = PE_IMAGE_BASE + u64::from(PE_TEXT_RVA);

    let mut img = vec![0u8; PE_TEXT_FILE_OFFSET];

    // 1. MS-DOS Header (`IMAGE_DOS_HEADER`: `MZ` + `e_lfanew = 0x80` at offset `0x3C`)
    img[0] = b'M';
    img[1] = b'Z';
    img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

    // 2. PE Signature (`PE\0\0` at `0x80`)
    let mut c = 0x80usize;
    img[c..c + 4].copy_from_slice(b"PE\0\0");
    c += 4;

    // 3. 20-byte COFF File Header (`TimeDateStamp = 0` for bit-identical reproducible builds)
    img[c..c + 2].copy_from_slice(&machine.to_le_bytes()); // Machine
    img[c + 2..c + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    img[c + 4..c + 8].copy_from_slice(&0u32.to_le_bytes()); // TimeDateStamp = 0
    img[c + 8..c + 12].copy_from_slice(&0u32.to_le_bytes()); // PointerToSymbolTable = 0
    img[c + 12..c + 16].copy_from_slice(&0u32.to_le_bytes()); // NumberOfSymbols = 0
    img[c + 16..c + 18].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader = 240
    // Characteristics: EXECUTABLE_IMAGE (0x0002) | LARGE_ADDRESS_AWARE (0x0020)
    img[c + 18..c + 20].copy_from_slice(&0x0022u16.to_le_bytes());
    c += 20;

    // 4. 240-byte PE32+ Optional Header (`Magic = 0x020B`)
    let opt = c;
    img[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // Magic = PE32+
    img[opt + 2] = 14; // MajorLinkerVersion
    img[opt + 4..opt + 8].copy_from_slice(&(raw_text_size as u32).to_le_bytes()); // SizeOfCode
    img[opt + 16..opt + 20].copy_from_slice(&PE_TEXT_RVA.to_le_bytes()); // AddressOfEntryPoint
    img[opt + 20..opt + 24].copy_from_slice(&PE_TEXT_RVA.to_le_bytes()); // BaseOfCode
    img[opt + 24..opt + 32].copy_from_slice(&PE_IMAGE_BASE.to_le_bytes()); // ImageBase
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    img[opt + 36..opt + 40].copy_from_slice(&(PE_FILE_ALIGN as u32).to_le_bytes()); // FileAlignment
    img[opt + 40..opt + 42].copy_from_slice(&6u16.to_le_bytes()); // MajorOperatingSystemVersion
    img[opt + 48..opt + 50].copy_from_slice(&6u16.to_le_bytes()); // MajorSubsystemVersion
    img[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes()); // SizeOfImage
    img[opt + 60..opt + 64].copy_from_slice(&(PE_TEXT_FILE_OFFSET as u32).to_le_bytes()); // SizeOfHeaders
    img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem = WINDOWS_CUI (3)
    // DllCharacteristics: HIGH_ENTROPY_VA (0x0020) | DYNAMIC_BASE (0x0040) | NX_COMPAT (0x0100)
    img[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes());
    img[opt + 72..opt + 80].copy_from_slice(&0x0010_0000u64.to_le_bytes()); // SizeOfStackReserve (1 MiB)
    img[opt + 80..opt + 88].copy_from_slice(&0x0000_4000u64.to_le_bytes()); // SizeOfStackCommit (16 KiB)
    img[opt + 88..opt + 96].copy_from_slice(&0x0010_0000u64.to_le_bytes()); // SizeOfHeapReserve
    img[opt + 96..opt + 104].copy_from_slice(&0x0000_1000u64.to_le_bytes()); // SizeOfHeapCommit
    img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes = 16
    c += 240;

    // 5. 40-byte `.text` Section Header (`IMAGE_SECTION_HEADER`)
    img[c..c + 6].copy_from_slice(b".text\0");
    img[c + 8..c + 12].copy_from_slice(&(text.len() as u32).to_le_bytes()); // VirtualSize
    img[c + 12..c + 16].copy_from_slice(&PE_TEXT_RVA.to_le_bytes()); // VirtualAddress
    img[c + 16..c + 20].copy_from_slice(&(raw_text_size as u32).to_le_bytes()); // SizeOfRawData
    img[c + 20..c + 24].copy_from_slice(&(PE_TEXT_FILE_OFFSET as u32).to_le_bytes()); // PointerToRawData
    // Characteristics: CNT_CODE (0x20) | MEM_EXECUTE (0x2000_0000) | MEM_READ (0x4000_0000)
    img[c + 36..c + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

    // 6. Append `.text` payload padded to `FileAlignment (0x200)`
    img.extend_from_slice(&text);
    img.resize(PE_TEXT_FILE_OFFSET + raw_text_size, 0);

    Ok(LinkedExecutable {
        format: BinaryFormat::Pe32Plus,
        target,
        entry_vaddr,
        image_bytes: img,
        slots,
    })
}

pub fn verify_pe32_plus_image(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() < PE_TEXT_FILE_OFFSET + PE_FILE_ALIGN || !bytes.len().is_multiple_of(PE_FILE_ALIGN)
    {
        return Err("PE32+ image truncated or not 512-byte FileAlignment padded");
    }
    if &bytes[..2] != b"MZ" {
        return Err("Missing MZ header");
    }
    let lfanew = u32::from_le_bytes([bytes[0x3C], bytes[0x3D], bytes[0x3E], bytes[0x3F]]) as usize;
    if bytes.get(lfanew..lfanew + 4) != Some(b"PE\0\0") {
        return Err("Missing PE\\0\\0 signature at e_lfanew");
    }
    let machine = u16::from_le_bytes([bytes[lfanew + 4], bytes[lfanew + 5]]);
    if !matches!(machine, 0x8664 | 0xAA64) {
        return Err("Unexpected COFF Machine architecture");
    }
    let opt_magic = u16::from_le_bytes([bytes[lfanew + 24], bytes[lfanew + 25]]);
    if opt_magic != 0x020B {
        return Err("Expected PE32+ Optional Header magic 0x020B");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use xtrn_codegen::{condense_region_tier0, simulate_condensed_u64, CondenseConfig};
    use xtrn_rvsdg::{lower_unmodified_rust_fn, PlacementRvsdgStore};

    fn compile_fn(src: &str, target: TargetArch) -> CondensedArtifact {
        let mut ir = PlacementRvsdgStore::new();
        let rep = lower_unmodified_rust_fn(src, &mut ir).expect("RVSDG lowers");
        condense_region_tier0(&ir, rep.region, CondenseConfig::default_for(target))
            .expect("condenses")
    }

    #[test]
    fn synthesizes_valid_deterministic_elf64_and_pe32_plus_executables() {
        let main_v1 = "fn main() -> u64 { let b = Box(40 + 2); return *b; }";

        // 1. Linux x86-64 ELF64
        let elf_x64 = synthesize_elf64_executable(
            TargetArch::X86_64SysV,
            &[SymbolFunction {
                name: "main".to_owned(),
                artifact: compile_fn(main_v1, TargetArch::X86_64SysV),
                hot_patch_slack: 128,
            }],
            "main",
        )
        .expect("ELF64 x86-64 links");
        verify_elf64_image(&elf_x64.image_bytes).expect("valid ELF64 headers");

        // 2. Linux AArch64 ELF64
        let elf_arm = synthesize_elf64_executable(
            TargetArch::AArch64,
            &[SymbolFunction {
                name: "main".to_owned(),
                artifact: compile_fn(main_v1, TargetArch::AArch64),
                hot_patch_slack: 128,
            }],
            "main",
        )
        .expect("ELF64 AArch64 links");
        verify_elf64_image(&elf_arm.image_bytes).expect("valid AArch64 ELF64 headers");

        // 3. Windows x86-64 PE32+ `.exe` (bit-identical across repeated builds)
        let pe_a = synthesize_pe32_plus_executable(
            TargetArch::X86_64Win64,
            &[SymbolFunction {
                name: "main".to_owned(),
                artifact: compile_fn(main_v1, TargetArch::X86_64Win64),
                hot_patch_slack: 128,
            }],
            "main",
        )
        .expect("PE32+ Win64 links");
        let pe_b = synthesize_pe32_plus_executable(
            TargetArch::X86_64Win64,
            &[SymbolFunction {
                name: "main".to_owned(),
                artifact: compile_fn(main_v1, TargetArch::X86_64Win64),
                hot_patch_slack: 128,
            }],
            "main",
        )
        .expect("PE32+ Win64 second link");
        verify_pe32_plus_image(&pe_a.image_bytes).expect("valid PE32+ headers");
        assert_eq!(pe_a.image_bytes, pe_b.image_bytes); // Deterministic timestamp-zero build!
    }

    #[test]
    fn hot_patches_pe32_plus_function_in_place_and_rejects_oversized_patch() {
        let v1_src = "fn main() -> u64 { return 7; }";
        let v2_src = "fn main() -> u64 { let b = Box(90 + 9); return *b; }";

        let mut exe = synthesize_pe32_plus_executable(
            TargetArch::X86_64Win64,
            &[SymbolFunction {
                name: "main".to_owned(),
                artifact: compile_fn(v1_src, TargetArch::X86_64Win64),
                hot_patch_slack: 128,
            }],
            "main",
        )
        .expect("initial PE32+ link");

        let replacement = compile_fn(v2_src, TargetArch::X86_64Win64);
        exe.hot_patch_function("main", &replacement)
            .expect("in-place hot-patch succeeds without relinking");
        verify_pe32_plus_image(&exe.image_bytes).expect("PE32+ headers remain valid after patch");

        // Extract hot-patched bytes straight out of the PE32+ `.text` slot and execute in verifier!
        let slot = exe.slots["main"];
        let extracted = CondensedArtifact {
            target: TargetArch::X86_64Win64,
            code_bytes: exe.image_bytes
                [slot.body_file_offset..slot.body_file_offset + slot.active_len]
                .to_vec(),
            aligned_frame_bytes: replacement.aligned_frame_bytes,
            pinned_cap_regs: Vec::new(),
        };
        assert_eq!(simulate_condensed_u64(&extracted, &[]), Ok(99));

        // Oversized adversarial payload must trap cleanly without corrupting image buffer
        let oversized = CondensedArtifact {
            target: TargetArch::X86_64Win64,
            code_bytes: vec![0x90; slot.body_capacity + 1],
            aligned_frame_bytes: 0,
            pinned_cap_regs: Vec::new(),
        };
        assert!(exe.hot_patch_function("main", &oversized).is_err());
    }
}
