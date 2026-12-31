#!/usr/bin/env python3
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-side static ARM64 ELF/SME2 disassembly audit via NDK llvm-objdump."""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TARGET_PREFIXES = (
    "fs_sme2_",
    "gemv_q4k_",
    "gemv_q40_",
    "gemv_q6k_",
)
TARGET_EXACT = {
    "gemv_packed_slice_cpu",
    "quantize_x_subblocks_checked",
}
HOT_NEON_USDOT_KERNELS = {
    "gemv_q4k_panel_usdot",
    "gemv_q40_panel_usdot",
}
HOT_NEON_SDOT_KERNELS = {
    "gemv_q6k_panel_sdot",
}
HOT_DECODE_KERNELS = HOT_NEON_USDOT_KERNELS | HOT_NEON_SDOT_KERNELS

BRANCH_MNEMS = {"b", "cbz", "cbnz", "tbz", "tbnz"}
STORE_MNEMS = {"str", "stp", "stur", "strb", "strh", "st1b", "st1h", "st1w", "st1d", "st1q"}
LOAD_MNEMS = {
    "ldr", "ldp", "ldur", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw",
    "ld1b", "ld1h", "ld1w", "ld1d", "ld1q",
}
SCALAR_FP_MNEMS = {
    "fadd", "fsub", "fmul", "fdiv", "fmadd", "fmsub", "fnmadd", "fnmsub", "fnmul",
    "fabs", "fneg", "fsqrt", "fmin", "fmax", "fminnm", "fmaxnm",
    "fcmp", "fcmpe", "fccmp", "fccmpe", "fcsel",
    "fcvt", "fcvtas", "fcvtau", "fcvtms", "fcvtmu", "fcvtns", "fcvtnu",
    "fcvtps", "fcvtpu", "fcvtzs", "fcvtzu", "scvtf", "ucvtf", "fmov",
    "frinta", "frinti", "frintm", "frintn", "frintp", "frintx", "frintz",
}

FUNC_HDR_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")
INST_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+[0-9a-fA-F]+\s+(\S+)(?:\s+(.*))?$")
CALLEE_SAVE_REG_RE = re.compile(r"\b(?:x1[9]|x2[0-9]|x30|d(?:[89]|1[0-5]))\b")
SCALAR_FP_REG_RE = re.compile(r"\b[hsd](?:[0-9]|[12][0-9]|3[01])\b")
VEC_REG_RE = re.compile(r"\b[vz](?:[0-9]|[12][0-9]|3[01])\.")
SP_SUB_RE = re.compile(r"^sp\s*,\s*sp\s*,\s*#(0x[0-9a-fA-F]+|[0-9]+)")
SP_PREINDEX_RE = re.compile(r"\[\s*sp\s*,\s*#-(0x[0-9a-fA-F]+|[0-9]+)\s*\]!")
IMM_HEX_DEC_RE = re.compile(r"^(0x[0-9a-fA-F]+|[0-9]+)$")


def extract_short_name(demangled_symbol: str) -> str:
    """Extract unqualified function name from a demangled C++/C symbol."""
    s = demangled_symbol.strip()
    if s.endswith(")"):
        depth = 0
        for idx in range(len(s) - 1, -1, -1):
            ch = s[idx]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    s = s[:idx].strip()
                    break
    if "::" in s:
        s = s.split("::")[-1].strip()
    return s


def matches_target_symbol(short_name: str) -> bool:
    """Return True if short_name matches audited SME2/GEMV symbol patterns."""
    if short_name in TARGET_EXACT:
        return True
    return any(short_name.startswith(prefix) for prefix in TARGET_PREFIXES)


def discover_objdump(explicit: Optional[str] = None) -> str:
    """Discover llvm-objdump from CLI arg, env vars, NDK, or PATH."""
    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    env_objdump = os.environ.get("OBJDUMP", "").strip()
    if env_objdump:
        candidates.append(env_objdump)

    for ndk_var in ("NDK", "ANDROID_NDK_HOME"):
        ndk_root = os.environ.get(ndk_var, "").strip()
        if ndk_root:
            candidates.extend(
                sorted(glob.glob(os.path.join(ndk_root, "toolchains/llvm/prebuilt/*/bin/llvm-objdump")))
            )

    android_home = os.environ.get("ANDROID_HOME", "").strip() or os.environ.get("ANDROID_SDK_ROOT", "").strip()
    if android_home:
        candidates.extend(
            sorted(glob.glob(os.path.join(android_home, "ndk/*/toolchains/llvm/prebuilt/*/bin/llvm-objdump")))
        )

    for tool in ("llvm-objdump", "aarch64-linux-android-objdump", "objdump"):
        found = shutil.which(tool)
        if found:
            candidates.append(found)

    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    raise FileNotFoundError(
        "Could not locate llvm-objdump (set --objdump, OBJDUMP, NDK, or ANDROID_NDK_HOME)"
    )


def _parse_int_imm(token: str) -> int:
    return int(token, 16) if token.lower().startswith("0x") else int(token, 10)


def _extract_branch_target(mnem: str, ops: str) -> Optional[int]:
    """Return numeric branch target address for direct PC-relative ARM64 branches."""
    if not (mnem in BRANCH_MNEMS or mnem.startswith("b.")):
        return None
    # Strip trailing objdump symbol annotations (<...>) and comments (// ...)
    # BEFORE splitting on commas, because C++ demangled prototypes contain commas.
    cleaned = re.sub(r"//.*$", "", ops)
    cleaned = re.sub(r"<.*$", "", cleaned).strip()
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        return None
    last = parts[-1]
    m = re.match(r"^(?:0x)?([0-9a-fA-F]+)$", last)
    if not m:
        return None
    return int(m.group(1), 16)


def _is_prologue_callee_save(mnem: str, ops: str) -> bool:
    if mnem not in ("stp", "str"):
        return False
    if "[sp" not in ops:
        return False
    reg_part = ops.split("[", 1)[0]
    return bool(CALLEE_SAVE_REG_RE.search(reg_part))


def _is_epilogue_callee_restore(mnem: str, ops: str) -> bool:
    if mnem not in ("ldp", "ldr"):
        return False
    if "[sp" not in ops:
        return False
    reg_part = ops.split("[", 1)[0]
    return bool(CALLEE_SAVE_REG_RE.search(reg_part))


def analyze_function(
    demangled_symbol: str,
    short_name: str,
    raw_lines: List[str],
    source_file: str = "",
) -> Dict[str, Any]:
    """Analyze parsed instruction lines of one ARM64 function."""
    insts: List[Tuple[int, str, str]] = []
    for line in raw_lines:
        m = INST_RE.match(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        mnem = m.group(2).lower()
        ops = (m.group(3) or "").strip()
        insts.append((addr, mnem, ops))

    if not insts:
        return {
            "symbol": demangled_symbol,
            "name": short_name,
            "address": "0x0",
            "source_file": source_file,
            "inst_count": 0,
            "frame_bytes": 0,
            "spill_stores": 0,
            "spill_loads": 0,
            "smstart_count": 0,
            "smstop_count": 0,
            "sm_transitions_in_loop": 0,
            "usdot_count": 0,
            "sdot_count": 0,
            "fmopa_count": 0,
            "luti4_count": 0,
            "fmlal_count": 0,
            "vzip_count": 0,
            "scalar_fp_ops": 0,
            "disasm_sha256": hashlib.sha256(b"").hexdigest(),
        }

    func_start = insts[0][0]
    func_end = insts[-1][0]

    # Identify backward-branch loop intervals [target, branch_addr].
    loops: List[Tuple[int, int]] = []
    for addr, mnem, ops in insts:
        target = _extract_branch_target(mnem, ops)
        if target is not None and func_start <= target <= addr <= func_end:
            loops.append((target, addr))

    first_loop_start = min((lo for lo, _ in loops), default=func_end + 1)
    last_loop_end = max((hi for _, hi in loops), default=func_start - 1)

    # Compute prologue stack frame size and entry/exit callee-save indices.
    # Handle LLVM shrink-wrapping where early-exit guards (e.g. cbz x1, ret)
    # precede the stack frame allocation.
    frame_bytes = 0
    prologue_indices = set()
    for idx, (addr, mnem, ops) in enumerate(insts[:32]):
        if addr >= first_loop_start:
            break
        if mnem == "sub":
            sm = SP_SUB_RE.match(ops)
            if sm:
                frame_bytes += _parse_int_imm(sm.group(1))
                prologue_indices.add(idx)
                continue
        pm = SP_PREINDEX_RE.search(ops)
        if pm and mnem in ("stp", "str"):
            frame_bytes += _parse_int_imm(pm.group(1))
            prologue_indices.add(idx)
            continue
        if _is_prologue_callee_save(mnem, ops):
            prologue_indices.add(idx)
            continue
        if mnem in ("bl", "blr", "ret"):
            break

    epilogue_indices = set()
    for idx in range(len(insts) - 1, max(-1, len(insts) - 32), -1):
        addr, mnem, ops = insts[idx]
        if addr <= last_loop_end:
            break
        if mnem == "ret":
            continue
        if mnem == "add" and ops.startswith("sp, sp,"):
            epilogue_indices.add(idx)
            continue
        if _is_epilogue_callee_restore(mnem, ops):
            epilogue_indices.add(idx)
            continue
        if epilogue_indices:
            break

    spill_stores = 0
    spill_loads = 0
    smstart_count = 0
    smstop_count = 0
    sm_transitions_in_loop = 0
    usdot_count = 0
    sdot_count = 0
    fmopa_count = 0
    luti4_count = 0
    fmlal_count = 0
    vzip_count = 0
    scalar_fp_ops = 0

    hasher = hashlib.sha256()

    for idx, (addr, mnem, ops) in enumerate(insts):
        norm_ops = re.sub(r"//.*$", "", ops).strip()
        hasher.update(f"{mnem} {norm_ops}\n".encode("utf-8"))

        in_loop = any(lo <= addr <= hi for lo, hi in loops)
        if in_loop and "[sp" in ops and idx not in prologue_indices and idx not in epilogue_indices:
            if mnem in STORE_MNEMS:
                spill_stores += 1
            elif mnem in LOAD_MNEMS:
                spill_loads += 1

        if mnem == "smstart":
            smstart_count += 1
            if in_loop:
                sm_transitions_in_loop += 1
        elif mnem == "smstop":
            smstop_count += 1
            if in_loop:
                sm_transitions_in_loop += 1
        elif mnem == "usdot":
            usdot_count += 1
        elif mnem == "sdot":
            sdot_count += 1
        elif mnem.startswith("fmopa") or mnem.startswith("bfmopa"):
            fmopa_count += 1
        elif mnem.startswith("luti4"):
            luti4_count += 1
        elif mnem.startswith("fmlal"):
            fmlal_count += 1
        elif mnem in ("zip1", "zip2"):
            vzip_count += 1

        if mnem in SCALAR_FP_MNEMS:
            if SCALAR_FP_REG_RE.search(norm_ops) and not VEC_REG_RE.search(norm_ops):
                scalar_fp_ops += 1

    return {
        "symbol": demangled_symbol,
        "name": short_name,
        "address": f"0x{func_start:x}",
        "source_file": source_file,
        "inst_count": len(insts),
        "frame_bytes": frame_bytes,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "smstart_count": smstart_count,
        "smstop_count": smstop_count,
        "sm_transitions_in_loop": sm_transitions_in_loop,
        "usdot_count": usdot_count,
        "sdot_count": sdot_count,
        "fmopa_count": fmopa_count,
        "luti4_count": luti4_count,
        "fmlal_count": fmlal_count,
        "vzip_count": vzip_count,
        "scalar_fp_ops": scalar_fp_ops,
        "disasm_sha256": hasher.hexdigest(),
    }


def parse_disassembly_text(disasm_text: str, source_file: str = "") -> List[Dict[str, Any]]:
    """Parse llvm-objdump -d -C output and return metrics for matching symbols."""
    results: List[Dict[str, Any]] = []
    current_symbol: Optional[str] = None
    current_short: Optional[str] = None
    current_lines: List[str] = []

    def flush() -> None:
        if current_symbol is not None and current_short is not None:
            if matches_target_symbol(current_short):
                results.append(
                    analyze_function(current_symbol, current_short, current_lines, source_file)
                )

    for line in disasm_text.splitlines():
        hm = FUNC_HDR_RE.match(line)
        if hm:
            flush()
            current_symbol = hm.group(1)
            current_short = extract_short_name(current_symbol)
            current_lines = []
        elif current_symbol is not None:
            if not line.strip():
                flush()
                current_symbol = None
                current_short = None
                current_lines = []
            else:
                current_lines.append(line)

    flush()
    return results


def collect_target_files(target: Path) -> List[Path]:
    """Return sorted list of ELF files (.so/.o/.a) for a file or directory target."""
    if target.is_file():
        return [target]
    if target.is_dir():
        found: List[Path] = []
        for ext in ("*.so", "*.o", "*.a"):
            found.extend(target.rglob(ext))
        return sorted(set(found))
    raise FileNotFoundError(f"Target does not exist: {target}")


def evaluate_strict(
    symbols: List[Dict[str, Any]],
    max_decode_spills: Optional[int] = None,
    require_decode_kernels: bool = False,
) -> Tuple[bool, List[str]]:
    """Evaluate strict static audit gates; returns (passed, violations)."""
    violations: List[str] = []
    if not symbols:
        violations.append("no matching SME2/GEMV symbols found in audited target")
        return False, violations

    if require_decode_kernels:
        by_name: Dict[str, List[Dict[str, Any]]] = {}
        for entry in symbols:
            by_name.setdefault(entry["name"], []).append(entry)
        for req_name in sorted(HOT_DECODE_KERNELS):
            matches = by_name.get(req_name, [])
            if not matches:
                violations.append(f"{req_name}: required hot decode kernel missing from target")
            elif not any(m.get("inst_count", 0) > 0 for m in matches):
                violations.append(f"{req_name}: required hot decode kernel has 0 parsed instructions")

    for entry in symbols:
        name = entry["name"]
        if entry.get("inst_count", 0) == 0:
            violations.append(f"{name}: matched symbol has 0 parsed instructions")
        spills = entry["spill_stores"] + entry["spill_loads"]
        if entry["sm_transitions_in_loop"] > 0:
            violations.append(
                f"{name}: smstart/smstop inside backward-branch loop "
                f"(count={entry['sm_transitions_in_loop']})"
            )
        if name in HOT_DECODE_KERNELS:
            if entry["smstart_count"] > 0 or entry["smstop_count"] > 0:
                violations.append(
                    f"{name}: hot NEON decode kernel contains smstart/smstop "
                    f"({entry['smstart_count']}/{entry['smstop_count']})"
                )
        if name in HOT_NEON_USDOT_KERNELS and entry["usdot_count"] == 0:
            violations.append(f"{name}: expected usdot instructions, found 0 (scalar fallback?)")
        if name in HOT_NEON_SDOT_KERNELS and entry["sdot_count"] == 0:
            violations.append(f"{name}: expected sdot instructions, found 0 (scalar fallback?)")

        if name in HOT_DECODE_KERNELS:
            if max_decode_spills is not None:
                if spills > max_decode_spills:
                    violations.append(
                        f"{name}: decode-loop spills {spills} > --max-decode-spills {max_decode_spills}"
                    )
            else:
                # Enforce zero spills on kernels whose clean baseline is zero;
                # kernels with non-zero baseline (e.g. Q6_K outer loop) are reported
                # unless --max-decode-spills is explicitly set.
                if name in HOT_NEON_USDOT_KERNELS and spills > 0:
                    violations.append(
                        f"{name}: unexpected decode-loop spills {spills} (baseline is 0)"
                    )

    return len(violations) == 0, violations


def run_audit(
    target: Path,
    objdump_bin: str,
    strict: bool = False,
    max_decode_spills: Optional[int] = None,
    require_decode_kernels: bool = False,
) -> Dict[str, Any]:
    """Disassemble target ELF(s) and build the full audit JSON report."""
    files = collect_target_files(target)
    all_symbols: List[Dict[str, Any]] = []
    for fpath in files:
        proc = subprocess.run(
            [objdump_bin, "-d", "-C", str(fpath)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{objdump_bin} failed on {fpath} (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        all_symbols.extend(parse_disassembly_text(proc.stdout, source_file=str(fpath)))

    passed, violations = evaluate_strict(
        all_symbols,
        max_decode_spills=max_decode_spills,
        require_decode_kernels=require_decode_kernels,
    )
    decode_spills = {
        s["name"]: {
            "spill_stores": s["spill_stores"],
            "spill_loads": s["spill_loads"],
            "total": s["spill_stores"] + s["spill_loads"],
        }
        for s in all_symbols
        if s["name"] in HOT_DECODE_KERNELS
    }
    report: Dict[str, Any] = {
        "schema": "freesched.arm64-sme2-audit.v1",
        "target": str(target),
        "objdump": objdump_bin,
        "strict": strict,
        "max_decode_spills": max_decode_spills,
        "symbol_count": len(all_symbols),
        "passed": passed if strict else True,
        "strict_passed": passed,
        "violations": violations,
        "decode_spills_summary": decode_spills,
        "symbols": all_symbols,
    }
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static ARM64/SME2 ELF disassembly audit using NDK llvm-objdump."
    )
    parser.add_argument("--target", required=True, help="Path to libfreesched.so or object directory")
    parser.add_argument("--objdump", default=None, help="Path to llvm-objdump binary")
    parser.add_argument("--out-json", default=None, help="Write JSON report to this path")
    parser.add_argument("--strict", action="store_true", help="Fail closed on gate violations")
    parser.add_argument(
        "--max-decode-spills",
        type=int,
        default=None,
        help="Max allowed decode-loop stack spills per hot decode kernel",
    )
    parser.add_argument(
        "--require-decode-kernels",
        action="store_true",
        help="Require all hot NEON decode kernels to be present with >0 parsed instructions",
    )
    args = parser.parse_args(argv)

    if args.max_decode_spills is not None and args.max_decode_spills < 0:
        print("ERROR: --max-decode-spills must be >= 0", file=sys.stderr)
        return 2

    try:
        objdump_bin = discover_objdump(args.objdump)
        report = run_audit(
            Path(args.target),
            objdump_bin,
            strict=args.strict,
            max_decode_spills=args.max_decode_spills,
            require_decode_kernels=args.require_decode_kernels,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2) + "\n"
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        tmp_path.write_text(rendered, encoding="utf-8")
        os.replace(tmp_path, out_path)
        print(
            f"arm64_sme2_audit: symbols={report['symbol_count']} "
            f"strict_passed={report['strict_passed']} out={out_path}"
        )
    else:
        sys.stdout.write(rendered)

    if args.strict and not report["strict_passed"]:
        for v in report["violations"]:
            print(f"AUDIT VIOLATION: {v}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
