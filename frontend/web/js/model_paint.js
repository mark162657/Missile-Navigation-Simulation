// Procedural 2048x512 authentic US Navy BGM-109E Tomahawk Block V / Va livery texture.
// Supports both Block Vb Tactical Haze Gray (FS 36375) and 2026 Block Va Stealth Black MST.
export function buildModelPaint(gl, stealthBlack = false) {
  const W = 2048, H = 512;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  const ink = stealthBlack ? "rgba(164, 174, 184, 0.82)" : "rgba(30, 38, 46, 0.86)";
  const subtle = stealthBlack ? "rgba(116, 126, 136, 0.62)" : "rgba(48, 58, 68, 0.68)";
  const seamDark = stealthBlack ? "rgba(6, 8, 10, 0.88)" : "rgba(34, 43, 52, 0.72)";
  const seamHi = stealthBlack ? "rgba(74, 82, 92, 0.45)" : "rgba(242, 246, 250, 0.42)";
  const accent = stealthBlack ? "rgba(202, 170, 58, 0.85)" : "rgba(232, 178, 40, 0.88)";

  // UV.x = (local_x + 2.75) / 5.75
  const xOf = (bodyX) => Math.round(((bodyX + 2.75) / 5.75) * W);
  const bar = (x, y, w, h, color) => {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  };

  // 1. Circumferential modular section seams & micro-rivet rows
  for (const bx of [-2.35, -1.55, -1.14, -0.30, 0.36, 1.05, 1.62, 2.12]) {
    const sx = xOf(bx);
    bar(sx, 0, 3, H, seamDark);
    bar(sx + 3, 0, 2, H, seamHi);
    for (let y = 4; y < H; y += 14) {
      bar(sx - 6, y, 2, 2, subtle);
      bar(sx + 7, y, 2, 2, subtle);
    }
  }

  // 2. Longitudinal dorsal & ventral fastener seams
  for (const yRow of [128, 384]) {
    const x0 = xOf(-2.20), x1 = xOf(2.05);
    bar(x0, yRow - 1, x1 - x0, 2, seamDark);
    for (let x = xOf(-2.15); x < xOf(2.00); x += 18) {
      bar(x, yRow - 6, 2, 2, subtle);
      bar(x, yRow + 5, 2, 2, subtle);
    }
  }

  // 3. Thin dark demarcation rings bordering the yellow HE warhead band (+1.44..+1.52)
  bar(xOf(1.522), 0, 4, H, seamDark);
  bar(xOf(1.434), 0, 4, H, seamDark);

  // Thin olive-yellow circumferential handling band on 2026 Stealth Black MST
  if (stealthBlack) {
    bar(xOf(-1.32), 0, 14, H, accent);
    bar(xOf(-1.33), 0, 3, H, seamDark);
    bar(xOf(-1.28), 0, 3, H, seamDark);
  }

  // 4. Port & starboard authentic tactical stencils, hatches & warning placards
  // With UNPACK_FLIP_Y_WEBGL = true: canvas y=256 -> starboard (+Y), y=476 -> port (-Y), y=384 -> dorsal (+Z)
  for (const yc of [256, 476]) {
    ctx.fillStyle = ink;
    ctx.font = "700 32px 'Arial Narrow', Arial, sans-serif";
    ctx.fillText("U.S. NAVY", xOf(0.56), yc + 4);

    ctx.fillStyle = subtle;
    ctx.font = "700 16px monospace";
    ctx.fillText(stealthBlack ? "BGM-109E  MST" : "BGM-109E  BLK V", xOf(0.56), yc + 26);

    // Forward avionics / warhead inspection hatch with corner fasteners
    const hx = xOf(1.12);
    ctx.strokeStyle = subtle;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(hx, yc - 24, 96, 48, 6);
    ctx.stroke();
    for (const fx of [hx + 6, hx + 86]) {
      for (const fy of [yc - 18, yc + 14]) bar(fx, fy, 4, 4, ink);
    }

    // Aft propulsion service hatch + DANGER EXHAUST chevron/placard
    const ax = xOf(-1.82);
    ctx.strokeStyle = subtle;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(ax, yc - 22, 124, 44, 6);
    ctx.stroke();
    bar(ax + 10, yc - 12, 10, 24, accent);
    ctx.fillStyle = subtle;
    ctx.font = "700 14px monospace";
    ctx.fillText("EXHAUST", ax + 28, yc + 5);

    // Lifting station marks
    for (const lx of [xOf(0.92), xOf(-0.94)]) {
      bar(lx - 2, yc - 34, 4, 16, accent);
      bar(lx - 10, yc - 26, 20, 3, ink);
    }

    // Aft tailcone caution stripe
    bar(xOf(-2.22), yc - 18, 8, 36, accent);
  }

  // 5. Dorsal "NO STEP" stencils along upper spine
  for (const bx of [0.65, -0.58]) {
    const sx = xOf(bx);
    ctx.strokeStyle = subtle;
    ctx.lineWidth = 2;
    ctx.strokeRect(sx - 8, 370, 110, 26);
    ctx.fillStyle = ink;
    ctx.font = "700 15px monospace";
    ctx.fillText("NO STEP", sx + 10, 388);
  }

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  return texture;
}
