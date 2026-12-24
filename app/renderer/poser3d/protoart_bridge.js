// 🎭 Protoart Studio's side of the 3D pose stage (poser3d/; the bodies come from protoart_glb.js): the ComfyUI-only buttons
// hidden, and "Use for Pose" / "Use for Depth", which hand the stage's control passes (the OpenPose skeleton, depth,
// the shaded mannequins and each person's keypoints) to the app window around this page.
// Written for Protoart Studio (Apache-2.0, like the editor it sits on: see LICENSE, NOTICE, PROTOART-CHANGES.txt).
/* global captureRenderControlBundle, renderForExport,
   targetWidth, targetHeight, autoSyncEnabled:writable, showStatus */
(function () {
  "use strict";
  // nothing is sent to a ComfyUI server here
  try { autoSyncEnabled = false; } catch (e) { /* (older editor) */ }
  for (const id of ["btn-send-memory", "btn-check-send", "btn-generate", "btn-save-input"]) {
    const b = document.getElementById(id);
    if (b) b.style.display = "none";
  }
  const child = document.getElementById("child-size-group");  // (no child mannequin here)
  if (child) child.style.setProperty("display", "none", "important");
  const sync = document.querySelector(".autosync-toggle");
  if (sync) sync.style.display = "none";

  function send(kind) {
    let bundle = null;
    try {
      renderForExport();
      bundle = captureRenderControlBundle({ width: targetWidth, height: targetHeight });
    } catch (e) {
      if (typeof showStatus === "function") showStatus("Couldn't capture the stage: " + (e.message || e), "error");
      return;
    }
    if (!bundle || !bundle.passes) return;
    const people = ((bundle.keypoints || {}).people || []).map((p) => p.pose_keypoints_2d || []);
    window.parent.postMessage({
      type: "protoart:poser3d", kind,
      width: bundle.width, height: bundle.height,
      passes: { openpose: bundle.passes.openpose, depth: bundle.passes.depth, mannequin: bundle.passes.shaded_mesh,
                normal: bundle.passes.normal },
      people,
    }, "*");
  }

  // the app's buttons, first in the bottom dock
  const dock = document.querySelector(".dock-group--primary");
  if (dock) {
    const mk = (label, title, fn, accent) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "dock-btn" + (accent ? " dock-btn--accent" : "");
      b.textContent = label;
      b.title = title;
      b.addEventListener("click", fn);
      dock.insertBefore(b, dock.firstChild);
      return b;
    };
    mk("✕ Close", "Back to Protoart Studio without using the stage", () => window.parent.postMessage({ type: "protoart:poser3d", kind: "close" }, "*"));
    mk("🌊 Use for Depth", "The stage's depth map: the bodies' shapes and how they're turned (strongest)", () => send("depth"));
    mk("🦴 Use for Pose", "The people's poses, exactly where you put them, as the pose picture", () => send("pose"), true);
  }
})();
