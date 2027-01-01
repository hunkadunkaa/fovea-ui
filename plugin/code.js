const OVERLAY_NAME = "🔥 AI Heatmap Overlay";

figma.showUI(__html__, { width: 340, height: 620, themeColors: true });

let selectionSeq = 0;

function getSelectedFramesAll() {
  const sel = figma.currentPage.selection || [];
  return sel.filter(
    (n) => n && typeof n.exportAsync === "function" && n.width > 0 && n.height > 0
  );
}

function getSelectedFrames() {
  return getSelectedFramesAll().slice(0, 2);
}

function findOverlayInTarget(node) {
  if ("findOne" in node) {
    const inside = node.findOne((n) => n.name === OVERLAY_NAME);
    if (inside) return inside;
  }
  if (node.parent && "children" in node.parent) {
    return node.parent.children.find((n) => n.name === OVERLAY_NAME) || null;
  }
  return null;
}

function removeExistingOverlay(node) {
  let removed = false;
  if ("findAll" in node) {
    for (const child of node.findAll((n) => n.name === OVERLAY_NAME)) {
      child.remove();
      removed = true;
    }
  }
  if (node.parent && "children" in node.parent) {
    for (const sibling of [...node.parent.children]) {
      if (sibling.name === OVERLAY_NAME) {
        sibling.remove();
        removed = true;
      }
    }
  }
  return removed;
}

async function exportCleanPng(node, widthPx) {
  const existing = findOverlayInTarget(node);
  const prevVisible = existing ? existing.visible : true;
  if (existing) existing.visible = false;
  try {
    return await node.exportAsync({
      format: "PNG",
      constraint: { type: "WIDTH", value: widthPx },
    });
  } finally {
    if (existing) existing.visible = prevVisible;
  }
}

function readSavedResult(node) {
  const existing = findOverlayInTarget(node);
  if (!existing || typeof existing.getPluginData !== "function") return null;
  try {
    const raw = existing.getPluginData("heatmapResult");
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

async function sendSelectionState() {
  const seq = ++selectionSeq;
  const allFrames = getSelectedFramesAll();
  const totalSelected = allFrames.length;
  // Export thumbnails for up to 2 frames (single or A/B); for >=3 batch mode, send lightweight metadata
  const previewLimit = totalSelected <= 2 ? totalSelected : 2;
  const payload = [];

  for (let i = 0; i < allFrames.length; i++) {
    const n = allFrames[i];
    let previewBytes = null;
    if (i < previewLimit) {
      try {
        previewBytes = await exportCleanPng(n, 96);
      } catch (_) {
        previewBytes = null;
      }
      if (seq !== selectionSeq) return;
    }
    payload.push({
      id: n.id,
      name: n.name,
      width: Math.round(n.width),
      height: Math.round(n.height),
      previewBytes,
      savedResult: readSavedResult(n),
    });
  }

  if (seq !== selectionSeq) return;
  figma.ui.postMessage({ type: "selection", frames: payload, totalSelected });
}

// --- Z-Order Occlusion & Structural UI Metadata Extraction ---
function getSolidFillInfo(node) {
  if (!("fills" in node) || !Array.isArray(node.fills)) return null;
  const nodeOpacity = typeof node.opacity === "number" ? node.opacity : 1;
  for (let i = node.fills.length - 1; i >= 0; i--) {
    const f = node.fills[i];
    if (!f || f.visible === false || f.type !== "SOLID" || !f.color) continue;
    const effOpacity = (typeof f.opacity === "number" ? f.opacity : 1) * nodeOpacity;
    const lum = 0.2126 * f.color.r + 0.7152 * f.color.g + 0.0722 * f.color.b;
    return { opacity: effOpacity, lum };
  }
  return null;
}

function overlapRatio(inner, outer) {
  const x0 = Math.max(inner.x, outer.x);
  const y0 = Math.max(inner.y, outer.y);
  const x1 = Math.min(inner.x + inner.w, outer.x + outer.w);
  const y1 = Math.min(inner.y + inner.h, outer.y + outer.h);
  if (x1 <= x0 || y1 <= y0) return 0;
  const inter = (x1 - x0) * (y1 - y0);
  const innerArea = Math.max(1e-8, inner.w * inner.h);
  return inter / innerArea;
}

function isOccludedBy(rect, opaqueRects) {
  for (const oc of opaqueRects) {
    if (overlapRatio(rect, oc) >= 0.7) return true;
  }
  return false;
}

function looksLikeButtonGeometry(node, areaRatio, box) {
  if (areaRatio < 0.006 || areaRatio > 0.2) return false;
  const aspect = box.width / Math.max(1, box.height);
  if (aspect < 1.35 || aspect > 8.5) return false;
  const fill = getSolidFillInfo(node);
  if (!fill || fill.opacity < 0.5) return false;
  if ("findOne" in node) {
    const label = node.findOne(
      (c) => c.type === "TEXT" && c.visible !== false && typeof c.characters === "string" && c.characters.trim().length > 0 && c.characters.trim().length <= 32
    );
    if (label) return true;
  }
  return false;
}

function hasBlurEffect(node) {
  if (!("effects" in node) || !Array.isArray(node.effects)) return false;
  return node.effects.some(
    (e) => e && e.visible !== false && (e.type === "LAYER_BLUR" || e.type === "BACKGROUND_BLUR")
  );
}

function hasVisiblePaint(node) {
  if ("fills" in node && Array.isArray(node.fills)) {
    if (node.fills.some((f) => f && f.visible !== false && (typeof f.opacity !== "number" || f.opacity > 0.05))) {
      return true;
    }
  }
  if ("strokes" in node && Array.isArray(node.strokes)) {
    if (node.strokes.some((s) => s && s.visible !== false)) return true;
  }
  return false;
}

function dedupeNestedAoi(boxes) {
  // Prefer more specific child cards over giant transparent wrapper frames that enclose them
  const kept = [];
  // Sort smaller-to-larger so specific cards win over their enclosing wrapper
  const sorted = [...boxes].sort((a, b) => a.w * a.h - b.w * b.h);
  for (const cand of sorted) {
    let redundant = false;
    for (const k of kept) {
      // If cand mostly encloses an already-kept box (or vice versa >= 72% overlap), drop the larger wrapper
      if (overlapRatio(k, cand) >= 0.72 || overlapRatio(cand, k) >= 0.72) {
        redundant = true;
        break;
      }
    }
    if (!redundant) kept.push(cand);
  }
  return kept.slice(0, 10);
}

function extractUiMetadata(frame) {
  const uiBoxes = [];
  const rawAoiBoxes = [];
  const opaqueRects = [];
  const rootBox = frame.absoluteBoundingBox;
  if (!rootBox || rootBox.width <= 0 || rootBox.height <= 0) {
    return { uiBoxes, aoiBoxes: [] };
  }
  const rootX0 = rootBox.x;
  const rootY0 = rootBox.y;
  const rootX1 = rootBox.x + rootBox.width;
  const rootY1 = rootBox.y + rootBox.height;
  const frameArea = rootBox.width * rootBox.height;

  // Walk in reverse child order (top-to-bottom z-order) so higher overlays/BottomSheets occlude lower elements
  function walk(node, depth) {
    if (!node || node.visible === false || node.name === OVERLAY_NAME) return false;
    const nodeOpacity = typeof node.opacity === "number" ? node.opacity : 1;
    if (nodeOpacity < 0.05) return false;

    // Skip decorative blur/glow graphics (e.g. background glow ellipses)
    if (depth > 0 && hasBlurEffect(node)) return false;

    const box = node.absoluteBoundingBox;
    let rect = null;
    let areaRatio = 0;

    if (box && box.width > 0 && box.height > 0 && depth > 0) {
      // Clip strictly against frame bounds FIRST so off-screen elements are discarded
      const cx0 = Math.max(rootX0, box.x);
      const cy0 = Math.max(rootY0, box.y);
      const cx1 = Math.min(rootX1, box.x + box.width);
      const cy1 = Math.min(rootY1, box.y + box.height);
      if (cx1 <= cx0 || cy1 <= cy0) return false; // completely outside frame!

      const visW = cx1 - cx0;
      const visH = cy1 - cy0;
      const nx = (cx0 - rootX0) / rootBox.width;
      const ny = (cy0 - rootY0) / rootBox.height;
      const nw = visW / rootBox.width;
      const nh = visH / rootBox.height;
      areaRatio = (visW * visH) / frameArea;
      rect = { x: nx, y: ny, w: nw, h: nh };

      // Skip if buried behind an opaque higher layer (e.g. BottomSheet / Modal)
      if (isOccludedBy(rect, opaqueRects)) return false;

      // Detect full-screen dark backdrop / scrim: stop walking siblings painted beneath it!
      const fillInfo = getSolidFillInfo(node);
      if (
        fillInfo &&
        areaRatio >= 0.78 &&
        fillInfo.lum < 0.25 &&
        fillInfo.opacity >= 0.25 &&
        fillInfo.opacity <= 0.98 &&
        !("children" in node && node.children.length > 0)
      ) {
        return "SCRIM_STOP";
      }

      if (nw > 0.01 && nh > 0.008) {
        if (node.type === "TEXT") {
          const fs = typeof node.fontSize === "number" ? node.fontSize : 14;
          if (fs >= 16 && uiBoxes.length < 24) {
            uiBoxes.push({
              x: nx,
              y: ny,
              w: nw,
              h: nh,
              weight: Math.min(1.0, 0.55 + (fs - 16) / 32),
            });
          }
        } else if (
          uiBoxes.length < 24 &&
          (looksLikeButtonGeometry(node, areaRatio, { width: visW, height: visH }) ||
            (/btn|button|cta|play|pause|banner|card/i.test(node.name || "") &&
              areaRatio >= 0.005 &&
              areaRatio <= 0.35))
        ) {
          uiBoxes.push({ x: nx, y: ny, w: nw, h: nh, weight: 0.85 });
        }

        // Only collect meaningful UI regions for AOI (skip raw decorative shapes & giant background frames)
        const isDecorativeShape =
          node.type === "ELLIPSE" ||
          node.type === "VECTOR" ||
          node.type === "STAR" ||
          node.type === "POLYGON" ||
          node.type === "LINE";
        const isBackgroundName = /background|glow|blur|scrim|overlay|backdrop/i.test(node.name || "");
        const isLayoutOnlyWrapper =
          (node.type === "FRAME" || node.type === "GROUP") &&
          !hasVisiblePaint(node) &&
          "children" in node &&
          node.children.length >= 2 &&
          areaRatio > 0.14;

        if (
          !isDecorativeShape &&
          !isBackgroundName &&
          !isLayoutOnlyWrapper &&
          depth <= 3 &&
          areaRatio >= 0.018 &&
          areaRatio <= 0.42 &&
          rawAoiBoxes.length < 18
        ) {
          rawAoiBoxes.push({
            name: (node.name || node.type || "Vùng").slice(0, 24),
            x: nx,
            y: ny,
            w: nw,
            h: nh,
          });
        }
      }
    }

    // Recurse top-to-bottom (children[last] is visually on top of children[0])
    if ("children" in node && depth < 5) {
      for (let i = node.children.length - 1; i >= 0; i--) {
        const signal = walk(node.children[i], depth + 1);
        if (signal === "SCRIM_STOP") {
          break;
        }
      }
    }

    // Register opaque covering containers (like BottomSheet / Modal cards) AFTER visiting their own children
    if (rect && depth > 0 && areaRatio >= 0.12 && areaRatio < 0.95) {
      const fillInfo = getSolidFillInfo(node);
      if (fillInfo && fillInfo.opacity >= 0.85) {
        opaqueRects.push(rect);
      }
    }

    return false;
  }

  walk(frame, 0);
  return { uiBoxes, aoiBoxes: dedupeNestedAoi(rawAoiBoxes) };
}

async function resolveNodeById(nodeId) {
  if (typeof figma.getNodeByIdAsync === "function") {
    return await figma.getNodeByIdAsync(nodeId);
  }
  return figma.getNodeById(nodeId);
}

figma.on("selectionchange", () => {
  sendSelectionState();
});
sendSelectionState();

// Inform UI whether this model version was previously downloaded (so 1st run lets user choose, 2nd+ auto-loads from cache)
(async () => {
  try {
    const cachedVersion = await figma.clientStorage.getAsync("heatmap_model_version");
    figma.ui.postMessage({ type: "init-meta", cachedVersion: cachedVersion || null });
  } catch (_) {
    figma.ui.postMessage({ type: "init-meta", cachedVersion: null });
  }
})();

figma.ui.onmessage = async (msg) => {
  if (msg.type === "export-frames") {
    const frames = getSelectedFramesAll();
    if (frames.length === 0) {
      figma.ui.postMessage({ type: "error", message: "Hãy chọn ít nhất 1 màn hình trên Figma trước." });
      return;
    }
    try {
      const items = [];
      for (const node of frames) {
        const bytes = await exportCleanPng(node, 512);
        const meta = extractUiMetadata(node);
        items.push({
          id: node.id,
          name: node.name,
          width: Math.round(node.width),
          height: Math.round(node.height),
          bytes,
          uiBoxes: meta.uiBoxes,
          aoiBoxes: meta.aoiBoxes,
        });
      }
      figma.ui.postMessage({ type: "frames-exported", items });
    } catch (err) {
      figma.ui.postMessage({ type: "error", message: `Không xuất được ảnh: ${err.message || err}` });
    }
  } else if (msg.type === "apply-heatmap") {
    const node = msg.nodeId ? await resolveNodeById(msg.nodeId) : getSelectedFrames()[0];
    if (!node) {
      figma.ui.postMessage({ type: "error", message: "Không tìm thấy màn hình đích." });
      return;
    }
    try {
      removeExistingOverlay(node);
      const imageBytes = new Uint8Array(msg.bytes);
      const image = figma.createImage(imageBytes);

      const overlay = figma.createRectangle();
      overlay.name = OVERLAY_NAME;
      overlay.resize(Math.max(1, node.width), Math.max(1, node.height));
      overlay.fills = [{ type: "IMAGE", imageHash: image.hash, scaleMode: "FILL" }];
      overlay.opacity = typeof msg.opacity === "number" ? msg.opacity : 0.75;
      overlay.locked = true;
      if (msg.savedResult && typeof overlay.setPluginData === "function") {
        try {
          overlay.setPluginData("heatmapResult", JSON.stringify(msg.savedResult));
        } catch (_) {}
      }

      if ("appendChild" in node && node.type !== "INSTANCE") {
        node.appendChild(overlay);
        if ("layoutMode" in node && node.layoutMode !== "NONE") {
          overlay.layoutPositioning = "ABSOLUTE";
        }
        overlay.x = 0;
        overlay.y = 0;
        overlay.constraints = { horizontal: "STRETCH", vertical: "STRETCH" };
      } else if (node.parent && "appendChild" in node.parent) {
        const idx = node.parent.children.indexOf(node);
        node.parent.insertChild(idx + 1, overlay);
        if ("layoutMode" in node.parent && node.parent.layoutMode !== "NONE") {
          overlay.layoutPositioning = "ABSOLUTE";
        }
        overlay.x = node.x;
        overlay.y = node.y;
      }

      figma.ui.postMessage({ type: "applied", nodeId: node.id });
    } catch (err) {
      figma.ui.postMessage({ type: "error", message: `Không thể áp dụng lớp phủ: ${err.message || err}` });
    }
  } else if (msg.type === "update-opacity") {
    const opacity = Math.max(0.05, Math.min(1, Number(msg.opacity) || 0.75));
    for (const node of getSelectedFrames()) {
      const existing = findOverlayInTarget(node);
      if (existing) {
        existing.opacity = opacity;
      }
    }
  } else if (msg.type === "mark-model-cached") {
    try {
      await figma.clientStorage.setAsync("heatmap_model_version", String(msg.version || ""));
    } catch (_) {}
  } else if (msg.type === "remove-heatmap") {
    const frames = getSelectedFramesAll();
    for (const node of frames) {
      removeExistingOverlay(node);
    }
    figma.ui.postMessage({ type: "removed" });
  }
};
