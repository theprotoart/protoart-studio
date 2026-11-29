# Writing a Protoart Studio add-on

An add-on is a small tool that shows up as a card in **Tools → 🧩 Add-ons**. People install it by pasting your
GitHub or Codeberg repository's link into **Models → 📥 Add from link** and pressing **Install**.

A complete example is in [`addon-example/pixel-art`](addon-example/pixel-art).

## The files

Put these at the top of a GitHub or [Codeberg](https://codeberg.org) repository:

- `protoart-addon.json`: what the add-on is and what it asks for (below).
- your Python file (`addon.py` unless you name another in `entry`).
- a `LICENSE`.

## protoart-addon.json

| key | what it is |
|---|---|
| `id` | 2–41 lowercase letters, digits or dashes, e.g. `pixel-art` |
| `name`, `version`, `author`, `description`, `licence` | shown before installing |
| `entry` | the Python file with `run` (default `addon.py`) |
| `requirements` | Python packages, pinned, e.g. `["pillow==11.0.0"]`. Only ready-made wheels are installed (no building from source). |
| `network` | `true` if it needs the internet while running (shown to people before they install); default `false` |
| `inputs` | the card's controls, in order (below) |

Each input has an `id` and a `type`:

- `image`: a picture (your code gets its file path)
- `number`: with `min`, `max`, `step`, `default`
- `choice`: with `options` (a list of words) and `default`
- `text`: a line of text
- `toggle`: on / off

`label` and `hint` are shown next to it.

## run(inputs, ctx)

```python
def run(inputs, ctx):
    # inputs: {"image": "/path/to/picture.png", "size": 8, ...}
    ctx.progress(0.5, "Halfway")            # 0..1, with an optional message
    path = os.path.join(ctx.out_dir, "result.png")
    ...
    return {"images": [path], "text": "anything to show under the result"}
```

Save the pictures you return inside `ctx.out_dir`. They're added to the Library.

## What add-ons can and can't do

- Each add-on is installed at the exact commit people saw, into its own folder, with its own Python. Its packages
  can't change the app's.
- It runs in macOS's sandbox. It can read files, but it can only write inside its own folder, the job's output
  folder and the temporary folder. It has no internet unless `network` is `true`.
- Removing it deletes its folder and nothing else.
