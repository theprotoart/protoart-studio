#!/usr/bin/env node
// 🔏 Protoart Studio's update signing key.
//
//   node packaging/release_key.js new          once: makes the key. The private half stays in ~/.protoart-release
//                                              (never in this folder, never uploaded); the public half goes in
//                                              app/update_key.pub and is built into the app.
//   node packaging/release_key.js sign <dmg>   signs a DMG (make_dmg.sh does this by itself): writes <dmg>.sig,
//                                              to publish on the release next to the DMG and its .sha256.
//
// The app installs an update only if its .sig matches the public key built into it, so a release that someone else
// put on the GitHub page (with a stolen password, say) is refused. Keep a backup of ~/.protoart-release (a USB stick,
// a password manager): without it, the next versions can't be signed and friends have to update by hand once.
const crypto = require("crypto");
const fs = require("fs");
const os = require("os");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const KEY_DIR = path.join(os.homedir(), ".protoart-release");
const KEY = path.join(KEY_DIR, "update-signing-key.pem");
const PUB = path.join(ROOT, "app", "update_key.pub");

function message(name, sha) {  // what's signed: the file's name and its SHA-256 (the app checks the file against it)
  return Buffer.from(`protoart-studio-update\n${path.basename(name)}\n${String(sha).toLowerCase()}\n`, "utf8");
}

function sha256(file) {
  const h = crypto.createHash("sha256");
  const fd = fs.openSync(file, "r");
  const buf = Buffer.alloc(8 << 20);
  let n;
  while ((n = fs.readSync(fd, buf, 0, buf.length, null)) > 0) h.update(buf.subarray(0, n));
  fs.closeSync(fd);
  return h.digest("hex");
}

function main() {
  const [cmd, arg] = process.argv.slice(2);
  if (cmd === "new") {
    if (fs.existsSync(KEY)) {
      console.log(`You already have a signing key (${KEY}). Nothing changed.`);
      const pub = crypto.createPublicKey(fs.readFileSync(KEY)).export({ type: "spki", format: "pem" });
      if (!fs.existsSync(PUB) || fs.readFileSync(PUB, "utf8") !== pub) { fs.writeFileSync(PUB, pub); console.log("Public key written to app/update_key.pub."); }
      return;
    }
    const { privateKey, publicKey } = crypto.generateKeyPairSync("ed25519");
    fs.mkdirSync(KEY_DIR, { recursive: true, mode: 0o700 });
    fs.writeFileSync(KEY, privateKey.export({ type: "pkcs8", format: "pem" }), { mode: 0o600 });
    fs.writeFileSync(PUB, publicKey.export({ type: "spki", format: "pem" }));
    console.log("✅ Signing key made.");
    console.log(`   Private key (keep it secret, back it up): ${KEY}`);
    console.log("   Public key (built into the app): app/update_key.pub");
    return;
  }
  if (cmd === "sign") {
    if (!arg || !fs.existsSync(arg)) throw new Error("Give the DMG to sign.");
    if (!fs.existsSync(KEY)) throw new Error(`No signing key at ${KEY}: double-click "Make signing key.command" once first.`);
    const key = crypto.createPrivateKey(fs.readFileSync(KEY));
    const sha = sha256(arg);
    const sig = crypto.sign(null, message(arg, sha), key).toString("base64");
    // check it against the public key the app will use, so a mismatched key never reaches a release
    if (fs.existsSync(PUB) && !crypto.verify(null, message(arg, sha), crypto.createPublicKey(fs.readFileSync(PUB)), Buffer.from(sig, "base64")))
      throw new Error("The signing key doesn't match app/update_key.pub: the app wouldn't accept this update.");
    fs.writeFileSync(arg + ".sig", sig + "\n");
    console.log(`Signed: ${path.basename(arg)}.sig (publish it with the DMG and its .sha256)`);
    return;
  }
  console.log("Use: node packaging/release_key.js new | sign <file.dmg>");
}

if (require.main === module) {
  try { main(); } catch (e) { console.error("❌ " + e.message); process.exit(1); }
}
module.exports = { message };
