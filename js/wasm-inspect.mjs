// Build checks for compatmips.wasm, used by the tests, the benchmark and CI.
// Not part of the runtime SDK (package.json does not ship this file).

/**
 * Parse WebAssembly binary sections and count `i32x4.dot_i16x8_s`
 * (`0xfd 0xba 0x01`) byte sequences inside the Code section (section 10).
 *
 * It scans bytes rather than decoding instructions, so the count is an upper
 * bound; CI uses it to confirm the SIMD kernel was compiled in at all.
 */
export function countWasmSimdDotOps(wasmBytes) {
  const b = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  const header = [0x00, 0x61, 0x73, 0x6d, 0x01];
  if (b.length < 8 || header.some((byte, i) => b[i] !== byte)) {
    throw new Error("not a valid WebAssembly binary");
  }
  let pos = 8;
  const readU32Leb = () => {
    let result = 0;
    let shift = 0;
    while (true) {
      if (pos >= b.length) throw new Error("truncated LEB128 in WebAssembly binary");
      const byte = b[pos++];
      result |= (byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) return result >>> 0;
      shift += 7;
    }
  };

  const CODE_SECTION = 10;
  let count = 0;
  while (pos < b.length) {
    const sectionId = b[pos++];
    const sectionLen = readU32Leb();
    const sectionEnd = pos + sectionLen;
    if (sectionEnd > b.length) throw new Error("truncated section in WebAssembly binary");
    if (sectionId === CODE_SECTION) {
      for (let i = pos; i + 2 < sectionEnd; i++) {
        if (b[i] === 0xfd && b[i + 1] === 0xba && b[i + 2] === 0x01) count++;
      }
    }
    pos = sectionEnd;
  }
  return count;
}
