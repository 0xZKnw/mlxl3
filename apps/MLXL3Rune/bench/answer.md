## Summary

Rendering the whole window on the GPU from Rust removes **two front ends** (SwiftUI on the Mac, a webview on Windows) and the bridge process between the window and the engine. The trade is a *young framework* pinned to a development revision.

### What changes for the app

1. The engine and the window share one language, so `generate` can be a function call instead of a JSON frame on a pipe.
2. One layout engine, one text stack and one set of tokens draw every platform the same way.
3. Headless snapshots make every screen testable in CI, including the streaming state.

| Area | SwiftUI + Tauri | Rune |
| --- | --- | --- |
| Front ends | 2 | 1 |
| Text shaping | Core Text / browser | parley |
| Markdown | custom view | rune-kit |
| Tests | XCTest + Playwright | headless snapshots |

### The bridge loop

```rust
fn pump(events: &Receiver<Event>, state: &mut State) -> bool {
    let mut changed = false;
    while let Ok(event) = events.try_recv() {
        match event {
            Event::Delta { text, .. } => state.reply.push_str(&text),
            Event::Complete { stats } => state.finish(stats),
        }
        changed = true;
    }
    changed
}
```

> A UI that redraws only what changed spends its frames on the text that is still arriving.

### Risks

- The API still moves between revisions, so upgrades need a pass over the views.
- Accessibility goes through AccessKit, which must be checked with VoiceOver and Narrator.
- Input methods, menus and drag and drop need the same care as in any custom renderer.

