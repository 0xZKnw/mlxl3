//! Trellis controls on a 20 pt grid. Keep the existing character keys shared by
//! the pages. Seti file and language marks remain in OpenMono Nerd.
macro_rules! icons {
    ($($name:ident: $($key:literal)|+ => $body:literal,)+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum Mark { $($name,)+ }

        pub(crate) fn lookup(key: char) -> Option<Mark> {
            match key {
                $($($key)|+ => Some(Mark::$name),)+
                _ => None,
            }
        }

        #[cfg(not(kani))]
        impl Mark {
            pub(crate) fn icon(self) -> &'static rune::Icon {
                match self {
                    $(Self::$name => &rune::Icon {
                        name: concat!("trellis-", stringify!($name)),
                        view: 20.0,
                        body: concat!(
                            r#"<g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">"#,
                            $body, "</g>"
                        ),
                    },)+
                }
            }
        }

        #[cfg(test)]
        const ALL: &[Mark] = &[$(Mark::$name,)+];
    };
}

icons! {
    // Destinations. The terminal prompt sits inside a conversation bubble.
    Agent: '\u{EA85}' => r#"<path d="M5 2.5H15Q18 2.5 18 5.5V12Q18 15 15 15H9L4.5 18V15Q2 14.6 2 12V5.5Q2 2.5 5 2.5Z" fill="currentColor" fill-opacity=".1"/><path d="M6 6.3L8.6 8.8 6 11.3M11 11.3H14"/>"#,
    Decision: '\u{EAB3}' => r#"<path d="M2 5.3L4.1 7.5 8 3M2 13.5L4.1 15.7 8 11.2M11 5.5H18M11 13.7H16.5"/>"#,
    Server: '\u{EB50}' => r#"<rect x="2" y="2.5" width="16" height="6" rx="2"/><rect x="2" y="11.5" width="16" height="6" rx="2"/><path d="M5.5 5.5H6M5.5 14.5H6" stroke-width="2.2"/>"#,
    Image: '\u{F0976}' => r#"<rect x="2" y="2.5" width="16" height="15" rx="3"/><path d="M2.5 14L6.5 10 10 13.5 14.5 9 18 12.5"/><circle cx="12" cy="6.5" r="1.5" stroke="none" fill="currentColor"/>"#,
    Models: '\u{EBD2}' | '\u{EB23}' | '\u{EB2B}' => r#"<path d="M10 2L18.5 6 10 10 1.5 6Z" fill="currentColor" fill-opacity=".2"/><path d="M2 10L10 14 18 10M2 14L10 18 18 14"/>"#,
    Settings: '\u{EAF8}' => r#"<path d="M8.2 2H11.8L12.5 4.1 14 5 16.2 4.6 18 7.7 16.5 9.3V10.7L18 12.3 16.2 15.4 14 15 12.5 15.9 11.8 18H8.2L7.5 15.9 6 15 3.8 15.4 2 12.3 3.5 10.7V9.3L2 7.7 3.8 4.6 6 5 7.5 4.1Z"/><circle cx="10" cy="10" r="2.9"/>"#,
    Search: '\u{EA6D}' => r#"<circle cx="8.5" cy="8.5" r="6"/><path d="M13 13L17.5 17.5" stroke-width="2"/>"#,
    New: '\u{EA7F}' => r#"<path d="M10 3H5Q2.5 3 2.5 5.5V15Q2.5 17.5 5 17.5H14.5Q17 17.5 17 15V10M7.5 12.5L8.2 9.5 15.7 2Q16.5 1.2 17.7 2.4T18 4.3L10.5 11.8Z"/>"#,
    More: '\u{EA7C}' => r#"<path d="M3.5 10H3.6M10 10H10.1M16.4 10H16.5" stroke-width="3"/>"#,
    Sidebar: '\u{EBF3}' => r#"<rect x="2" y="3" width="16" height="14" rx="2.5"/><path d="M7.5 3V17H5Q2 17 2 14V6Q2 3 5 3Z" fill="currentColor" fill-opacity=".24"/>"#,
    Studio: '\u{EBF4}' => r#"<rect x="2" y="3" width="16" height="14" rx="2.5"/><path d="M12.5 3V17H15Q18 17 18 14V6Q18 3 15 3Z" fill="currentColor" fill-opacity=".24"/>"#,
    Sliders: '\u{EB52}' => r#"<path d="M2 6H10M14.5 6H18M2 14H5.5M10 14H18"/><circle cx="12.25" cy="6" r="2.25"/><circle cx="7.75" cy="14" r="2.25"/>"#,
    Width: '\u{EA99}' => r#"<path d="M2 3V17M18 3V17M5.5 6H14.5M5.5 10H14.5M5.5 14H11"/>"#,
    Text: '\u{F0262}' => r#"<path d="M2.5 4H17.5M2.5 8H13M2.5 12H17.5M2.5 16H10"/>"#,
    Downloads: '\u{F01A}' | '\u{EBFC}' | '\u{EA78}' => r#"<path d="M10 2.5V12M6 8.5L10 12.5 14 8.5M2.5 12.5V15Q2.5 17 4.5 17H15.5Q17.5 17 17.5 15V12.5"/>"#,
    Eject: '\u{F052}' | '\u{F01EA}' => r#"<path d="M10 3L17.5 12H2.5Z" fill="currentColor" fill-opacity=".2"/><path d="M3 16H17" stroke-width="2.3"/>"#,
    Folder: '\u{EA83}' => r#"<path d="M2 6Q2 3.5 4.5 3.5H8L10 6H15.5Q18 6 18 8.5V14.5Q18 17 15.5 17H4.5Q2 17 2 14.5Z"/>"#,
    AddFolder: '\u{EA80}' | '\u{EAF7}' => r#"<path d="M2 6Q2 3.5 4.5 3.5H8L10 6H15.5Q18 6 18 8.5V14.5Q18 17 15.5 17H4.5Q2 17 2 14.5ZM10 9V14M7.5 11.5H12.5"/>"#,

    // Composer and message actions.
    Tools: '\u{EB6D}' => r#"<rect x="2" y="2" width="6" height="6" rx="1.5"/><rect x="2" y="12" width="6" height="6" rx="1.5"/><rect x="12" y="12" width="6" height="6" rx="1.5"/><path d="M12 5H18M15 2V8"/>"#,
    Microphone: '\u{EC12}' | '\u{EC1C}' => r#"<rect x="7" y="1.75" width="6" height="10.5" rx="3"/><path d="M3.8 9A6.2 6.2 0 0 0 16.2 9M10 15.2V18.3"/>"#,
    Recording: '\u{F147D}' => r#"<path d="M2 8V12M6 5V15M10 2V18M14 6V14M18 8V12" stroke-width="2.3"/>"#,
    Up: '\u{EAA1}' | '\u{F005C}' => r#"<path d="M10 17V3M3.5 9.5L10 3 16.5 9.5" stroke-width="2.35"/>"#,
    Down: '\u{EA9A}' => r#"<path d="M10 3V17M3.5 10.5L10 17 16.5 10.5" stroke-width="2"/>"#,
    Copy: '\u{EBCC}' => r#"<rect x="7" y="7" width="10.5" height="11" rx="2"/><path d="M3.5 13Q2 13 2 11V4Q2 2 4 2H11Q13 2 13 3.5"/>"#,
    Edit: '\u{EA73}' => r#"<path d="M2 18L3 13.5 14 2.5Q15.5 1 17.2 2.8T17.5 6L6.5 17ZM12 4.5L15.5 8"/>"#,
    Refresh: '\u{EB37}' => r#"<path d="M17 3V8H12M17 8A7.25 7.25 0 1 0 16.5 13"/>"#,
    Speak: '\u{EB75}' => r#"<path d="M2 7H5L10 3V17L5 13H2ZM13 7A4 4 0 0 1 13 13M15.5 4A8 8 0 0 1 15.5 16"/>"#,
    Mute: '\u{EB24}' => r#"<path d="M2 7H5L10 3V17L5 13H2ZM13 8L17.5 12.5M17.5 8L13 12.5"/>"#,
    Branch: '\u{EA68}' => r#"<circle cx="5" cy="4" r="2.1"/><circle cx="5" cy="16" r="2.1"/><circle cx="15" cy="5" r="2.1"/><path d="M5 6V14M5 14C5 9 15 13 15 7"/>"#,
    Remember: '\u{EA61}' => r#"<path d="M4 18V4Q4 2 6 2H14Q16 2 16 4V18L10 14Z"/>"#,
    Plus: '\u{EA60}' => r#"<path d="M3 10H17M10 3V17" stroke-width="2"/>"#,
    Minus: '\u{EB3B}' | '\u{F0376}' => r#"<path d="M3 10H17" stroke-width="2"/>"#,
    Close: '\u{EA76}' => r#"<path d="M4 4L16 16M4 16L16 4" stroke-width="2"/>"#,
    Check: '\u{EAB2}' => r#"<path d="M2.5 10.5L7.5 15.5 17.5 4.5" stroke-width="2.3"/>"#,
    Chevron: '\u{EAB4}' => r#"<path d="M3.5 7L10 13.5 16.5 7" stroke-width="2.4"/>"#,
    Right: '\u{EAB6}' => r#"<path d="M7 3.5L13.5 10 7 16.5" stroke-width="2.4"/>"#,
    Back: '\u{EAB5}' => r#"<path d="M13 3L6 10 13 17" stroke-width="2.2"/>"#,
    Higher: '\u{EAB7}' => r#"<path d="M3.5 13L10 6.5 16.5 13" stroke-width="2.4"/>"#,
    Unfold: '\u{EB6E}' | '\u{EB73}' => r#"<path d="M5 7L10 2 15 7M5 13L10 18 15 13" stroke-width="2"/>"#,

    // Settings, models, Lab and images.
    Appearance: '\u{EB5C}' | '\u{EAC6}' => r#"<circle cx="10" cy="10" r="8"/><path d="M10 2A8 8 0 0 1 10 18Z" fill="currentColor" stroke="none"/>"#,
    Chip: '\u{EC19}' | '\u{F061A}' => r#"<rect x="4" y="4" width="12" height="12" rx="2"/><rect x="8" y="8" width="4" height="4" rx=".6" fill="currentColor"/><path d="M7 2V4M13 2V4M7 16V18M13 16V18M2 7H4M2 13H4M16 7H18M16 13H18"/>"#,
    Chat: '\u{EAC7}' | '\u{EA6B}' => r#"<path d="M18 9C18 13 14.8 16 10 16H8L3 18 4 14Q2 12 2 9C2 5 5.5 2.5 10 2.5S18 5 18 9Z"/><path d="M6 8H14M6 11.5H11"/>"#,
    Link: '\u{EB15}' => r#"<path d="M8 6L10.5 3.5A4.25 4.25 0 0 1 16.5 9.5L14 12M12 14L9.5 16.5A4.25 4.25 0 0 1 3.5 10.5L6 8M7.5 12.5L12.5 7.5"/>"#,
    Shield: '\u{EB53}' => r#"<path d="M10 1.5L17 4V9Q17 15 10 18.5Q3 15 3 9V4Z"/><path d="M7 9.5L9.2 11.7 13 7.5"/>"#,
    Updates: '\u{EA77}' => r#"<path d="M17.5 3V8H12.5M17.5 8A7.8 7.8 0 0 0 3.5 5.7M2.5 17V12H7.5M2.5 12A7.8 7.8 0 0 0 16.5 14.3"/>"#,
    Drive: '\u{EACE}' => r#"<rect x="2" y="10" width="16" height="6" rx="2"/><path d="M2.1 11.5L4.4 5Q4.8 4 6 4H14Q15.2 4 15.6 5L17.9 11.5M5 13H5.5M9 13H9.5"/>"#,
    Usage: '\u{F0128}' => r#"<path d="M3.5 16V11M10 16V4M16.5 16V8" stroke-width="3.6"/>"#,
    Compare: '\u{EB56}' => r#"<rect x="2" y="3" width="6.25" height="14" rx="1.8" fill="currentColor" fill-opacity=".25"/><rect x="11.75" y="3" width="6.25" height="14" rx="1.8"/>"#,
    History: '\u{EA82}' => r#"<path d="M2 3.5V8H6.5M2.5 8A7.7 7.7 0 1 1 3 13M10 5.5V10L13 12"/>"#,
    Desktop: '\u{F0379}' | '\u{EA7A}' => r#"<rect x="2" y="2.5" width="16" height="12" rx="2"/><path d="M10 14.5V17.5M6 17.5H14"/>"#,
    Brush: '\u{EBCF}' => r#"<path d="M6 11C7 8 16 1 17.5 2.5S12 13 9 14M6 11Q3 11 3 15L1.8 17.5Q9 19 9 14Z" fill="currentColor" fill-opacity=".15"/>"#,
    Vector: '\u{F0559}' => r#"<path d="M2 4H8M12 4H18M8 4Q4 5 3.5 13M12 4Q16 5 16.5 13"/><rect x="8" y="2" width="4" height="4" rx=".7"/><rect x="1.5" y="13" width="4" height="4" rx=".7"/><rect x="14.5" y="13" width="4" height="4" rx=".7"/>"#,
    Globe: '\u{EB01}' => r#"<circle cx="10" cy="10" r="8"/><ellipse cx="10" cy="10" rx="3.5" ry="8"/><path d="M2 10H18"/>"#,
    Lock: '\u{EA75}' => r#"<rect x="3.5" y="8" width="13" height="10" rx="2.5"/><path d="M6 8V6A4 4 0 0 1 14 6V8M10 12V14"/>"#,
    Document: '\u{EA7B}' => r#"<path d="M4 4Q4 2 6 2H11L16 7V16Q16 18 14 18H6Q4 18 4 16ZM11 2V7H16M7.5 11H12.5M7.5 14H11"/>"#,
    Trash: '\u{EA81}' => r#"<path d="M2 5H18M7 5V2H13V5M4 5L5 16Q5 18 7 18H13Q15 18 15 16L16 5M8 9V14M12 9V14"/>"#,
    Bell: '\u{EAA2}' => r#"<path d="M4.5 8A5.5 5.5 0 0 1 15.5 8Q15.5 12 18 14.5H2Q4.5 12 4.5 8ZM8 17A2.5 2.5 0 0 0 12 17"/>"#,
    Power: '\u{EB2D}' => r#"<path d="M10 2V9M5.5 4.8A7.2 7.2 0 1 0 14.5 4.8"/>"#,
    External: '\u{EB14}' => r#"<path d="M10 10L17 3M11 3H17V9M8 4H5Q3 4 3 6V15Q3 17 5 17H14Q16 17 16 15V12"/>"#,
    Warning: '\u{EA6C}' => r#"<path d="M8.6 3.5Q10 1 11.4 3.5L18 15Q19 17 16.5 17H3.5Q1 17 2 15ZM10 7V10.5M10 13.8V14"/>"#,
    Info: '\u{EA74}' => r#"<circle cx="10" cy="10" r="8"/><path d="M10 6V6.2M9 9.5H10V14H11"/>"#,
    Success: '\u{EBA4}' | '\u{EBB3}' => r#"<circle cx="10" cy="10" r="8"/><path d="M6 10L9 13 14 7.5"/>"#,
    Error: '\u{EA87}' => r#"<circle cx="10" cy="10" r="8"/><path d="M7 7L13 13M7 13L13 7"/>"#,
    Code: '\u{EAC4}' => r#"<path d="M6 5L1.5 10 6 15M14 5L18.5 10 14 15M11.5 3L8.5 17"/>"#,
    Expand: '\u{EB4C}' => r#"<path d="M3 9V3H9M3 3L8 8M17 11V17H11M17 17L12 12"/>"#,
    Collapse: '\u{EB4D}' => r#"<path d="M8.5 3V8.5H3M8.5 8.5L2.5 2.5M11.5 17V11.5H17M11.5 11.5L17.5 17.5"/>"#,
    Play: '\u{EB2C}' => r#"<path d="M5 3L17 10 5 17Z" fill="currentColor"/>"#,
    Stop: '\u{EBA5}' | '\u{EAD7}' => r#"<rect x="4" y="4" width="12" height="12" rx="2" fill="currentColor"/>"#,
    Pause: '\u{EAD1}' => r#"<path d="M6.5 4V16M13.5 4V16" stroke-width="3"/>"#,
    Clip: '\u{F03E2}' => r#"<path d="M16.8 9.2L9.4 16.6A4.5 4.5 0 0 1 3 10.2L10.2 3A3.2 3.2 0 0 1 14.8 7.6L8 14.4A1.8 1.8 0 0 1 5.5 11.9L11.7 5.7"/>"#,

    // Activity, attachments and the generation inspector.
    Thinking: '\u{F09D1}' => r#"<path d="M7 13C7 11 4 10 4 7.5A6 6 0 0 1 16 7.5C16 10 13 11 13 13ZM8 16H12M9 18.5H11"/>"#,
    Reading: '\u{F0C7C}' => r#"<path d="M8 17H4Q2 17 2 15V4Q2 2 4 2H13Q15 2 15 4V6M5.5 6H10"/><circle cx="12.5" cy="12.5" r="3.5"/><path d="M15 15L18 18"/>"#,
    GaugeOff: '\u{F0873}' => r#"<path d="M2 14A8 8 0 0 1 18 14M6 14H14"/>"#,
    GaugeLow: '\u{F0875}' => r#"<path d="M2 14A8 8 0 0 1 18 14M10 14L6.8 10.8" stroke-width="2"/>"#,
    GaugeMedium: '\u{F029A}' | '\u{F062E}' => r#"<path d="M2 14A8 8 0 0 1 18 14M10 14V9.5" stroke-width="2"/>"#,
    GaugeHigh: '\u{F0874}' | '\u{F04C5}' => r#"<path d="M2 14A8 8 0 0 1 18 14M10 14L13.2 10.8" stroke-width="2"/>"#,
    Instructions: '\u{F0633}' => r#"<path d="M3 4H17M3 8.5H11M3 13H7M10 14L13 17 18 11"/>"#,
    Package: '\u{EB29}' => r#"<path d="M2 6L10 2 18 6V14L10 18 2 14ZM2 6L10 10 18 6M10 10V18M6 4L14 8V11"/>"#,
    Model: '\u{EA8C}' => r#"<path d="M3 13.5V6.5L10 2.5 17 6.5V13.5L10 17.5ZM3 6.5L10 10.5 17 6.5M10 10.5V17.5"/><path d="M10 10.5L3 6.5V13.5L10 17.5Z" fill="currentColor" fill-opacity=".22" stroke="none"/>"#,
    Key: '\u{EB11}' => r#"<path d="M8.5 8A4.9 4.9 0 1 1 12 11.5L9 14.5H6.5V17H2.5V14Z"/><circle cx="14" cy="6" r=".7"/>"#,
    Upload: '\u{EAC1}' | '\u{EB18}' | '\u{EBAC}' => r#"<path d="M10 12V2M6 6L10 2 14 6M3 11V16Q3 18 5 18H15Q17 18 17 16V11"/>"#,
    Import: '\u{EB40}' => r#"<path d="M9 3H16Q18 3 18 5V15Q18 17 16 17H9M2 10H13M9 6L13 10 9 14"/>"#,
    Eye: '\u{F0208}' => r#"<path d="M1.5 10Q10 -2 18.5 10Q10 22 1.5 10Z"/><circle cx="10" cy="10" r="2.5"/>"#,
    Hidden: '\u{F0209}' => r#"<path d="M2 2L18 18M5 6Q3 7.5 1.5 10Q6 17 13 15M7 4.5Q14 2.5 18.5 10L16 13M8 8A3 3 0 0 0 12 12"/>"#,
    Preview: '\u{EB2F}' => r#"<rect x="2" y="3" width="16" height="14" rx="2.5"/><path d="M8.5 7L13 10 8.5 13Z" fill="currentColor"/>"#,
    Diff: '\u{EAE1}' => r#"<path d="M2 6H8M5 3V9M12 14H18M2 18L18 2"/>"#,
    Reuse: '\u{EAE2}' => r#"<path d="M8 4L2 10 8 16M2 10H11Q17 10 17 16"/>"#,
    Pulse: '\u{EB2A}' | '\u{EB31}' => r#"<path d="M1.5 10H5L8 3 12 17 15 10H18.5"/>"#,
    Help: '\u{EB32}' => r#"<circle cx="10" cy="10" r="8"/><path d="M7.5 7.7C7.5 4.5 13 4.5 13 7.5C13 10 10 9.5 10 11.5M10 14.5V14.6"/>"#,
    TextSize: '\u{EB69}' => r#"<path d="M2 6V4H12V6M7 4V16M4 16H10M12 10H18M15 10V16"/>"#,
    Quote: '\u{EB7B}' => r#"<path d="M3 5H8V10Q8 14 4 15M3 5V10H8M12 5H17V10Q17 14 13 15M12 5V10H17"/>"#,
    Network: '\u{EBAA}' => r#"<rect x="7.5" y="2" width="5" height="5" rx="1"/><rect x="2" y="13" width="5" height="5" rx="1"/><rect x="13" y="13" width="5" height="5" rx="1"/><path d="M10 7V10M4.5 13V10H15.5V13"/>"#,
    Calendar: '\u{EAB0}' => r#"<rect x="2.5" y="4" width="15" height="14" rx="2.5"/><path d="M6 2V6M14 2V6M3 9H17M6 13H9"/>"#,
    Shuffle: '\u{F01CE}' => r#"<rect x="2" y="2" width="16" height="16" rx="4"/><path d="M6 6H6.1M14 6H14.1M10 10H10.1M6 14H6.1M14 14H14.1" stroke-width="2.4"/>"#,
    Star: '\u{EA6A}' => r#"<path d="M10 1.5L12.7 7 18.5 7.7 14.2 12 15.3 18 10 15 4.7 18 5.8 12 1.5 7.7 7.3 7Z"/>"#,
    Send: '\u{EC0F}' => r#"<path d="M2 8L18 2 12 18 9 11ZM9 11L18 2"/>"#,
    Fast: '\u{EA86}' | '\u{F0241}' => r#"<path d="M11.5 1.5L3 11H9L8.5 18.5 17 8.5H11Z"/>"#,
    Recommended: '\u{EC10}' => r#"<circle cx="10" cy="8" r="5.8"/><path d="M6.5 13L5 18 10 16 15 18 13.5 13M7.5 8L9.5 10 12.5 6.5"/>"#,
    Flat: '\u{F0054}' => r#"<path d="M2 10H18M12 4L18 10 12 16"/>"#,
    Falling: '\u{F0043}' => r#"<path d="M4 4L16 16M7 16H16V7"/>"#,
    Circle: '\u{EABC}' => r#"<circle cx="10" cy="10" r="6.5"/>"#,
    Current: '\u{EA71}' => r#"<circle cx="10" cy="10" r="6.5"/><circle cx="10" cy="10" r="2.5" fill="currentColor"/>"#,
    Missing: '\u{EADF}' => r#"<path d="M10 17H5Q3 17 3 15V4Q3 2 5 2H11L16 7V9M11 2V7H16M13 13L18 18M18 13L13 18"/>"#,
    Binary: '\u{EAE8}' => r#"<rect x="2" y="5" width="6.5" height="10" rx="3"/><path d="M12 7L15 5V15M12 15H18"/>"#,
}

#[cfg(kani)]
#[kani::proof]
fn trellis_icon_routing() {
    let c: char = kani::any();
    let mark = lookup(c);
    // No Seti-UI language/file mark or regular text may be intercepted.
    if !matches!(c, '\u{EA60}'..='\u{EC84}' | '\u{F000}'..='\u{F8FF}' | '\u{F0000}'..='\u{F1FFF}') {
        assert!(mark.is_none());
    }
    assert_eq!(mark == Some(Mark::New), c == '\u{EA7F}');
    assert_eq!(mark == Some(Mark::Edit), c == '\u{EA73}');
    kani::cover!(mark == Some(Mark::New));
    kani::cover!(mark == Some(Mark::Edit));
    kani::cover!(c == '\u{E68B}' && mark.is_none());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::icon;
    use std::collections::HashSet;
    #[test]
    fn home_controls_keep_labels_hit_areas_and_navigation() {
        for width in [820.0, 1280.0] {
            let mut state = crate::State::default();
            crate::scene_home(&mut state);
            let mut ui = rune::Runtime::new(
                state,
                crate::view::view,
                (width, 700.0),
                rune::Env::default(),
            );
            ui.frame(0.0);
            let tree = ui.elements();
            for key in [
                "new-chat",
                "settings",
                "toggle-sidebar",
                "generation",
                "dictate",
                "send",
            ] {
                let button = tree.iter().find(|e| e.key.as_deref() == Some(key)).unwrap();
                assert_eq!(button.role, "button");
                assert!(button.label.as_ref().is_some_and(|s| !s.is_empty()));
                let [x, y, w, h] = button.rect;
                assert!(w >= 28.0 && h >= 28.0 && x >= 0.0 && x + w <= width);
                let prefix = format!("{}/", button.path);
                let mark = tree
                    .iter()
                    .find(|e| e.path.starts_with(&prefix) && e.role == "icon")
                    .unwrap();
                let [left, top, a, b] = mark.rect;
                assert!(
                    a > 0.0
                        && b == a
                        && left >= x
                        && top >= y
                        && left + a <= x + w
                        && top + b <= y + h,
                    "{key}"
                );
            }
            ui.click("settings");
            ui.frame(0.5);
            assert!(ui.find("settings-nav").is_some());
            ui.click("settings-back");
            ui.frame(1.0);
            assert!(ui.find("composer").is_some());
        }
    }

    #[test]
    fn destinations_and_actions_have_their_own_marks() {
        for (key, expected) in [
            (icon::AGENT, Mark::Agent),
            (icon::DECISION, Mark::Decision),
            (icon::SERVER, Mark::Server),
            (icon::IMAGE, Mark::Image),
            (icon::MODELS, Mark::Models),
            (icon::NEW, Mark::New),
            (icon::EDIT, Mark::Edit),
            (icon::FOLDER, Mark::Folder),
            (icon::FOLDER_ADD, Mark::AddFolder),
            (icon::COPY, Mark::Copy),
            (icon::CHECK, Mark::Check),
        ] {
            assert_eq!(lookup(key), Some(expected));
        }
        for name in ["rust", "shell", "python", "swift", "typescript"] {
            assert_eq!(lookup(crate::nerd::named(name).unwrap().0), None);
        }
        assert_eq!(lookup(char::MAX), None);
    }

    #[test]
    fn rune_rasterizes_distinct_marks_without_clipping() {
        assert!(!ALL.is_empty());
        for size in [10, 15, 17, 34] {
            let mut masks = HashSet::new();
            for mark in ALL {
                let icon = mark.icon();
                let mask = rune::text::icon::icon_coverage(icon, size);
                assert_eq!(mask.len(), (size * size) as usize);
                let ink = mask.iter().map(|&a| u32::from(a)).sum::<u32>();
                assert!(ink > size * size * 10, "empty or faint {mark:?} at {size}");
                assert!(ink < size * size * 170, "solid {mark:?} at {size}");
                if size == 34 {
                    for (i, &a) in mask.iter().enumerate() {
                        if matches!(i % 34, 0 | 33) || matches!(i / 34, 0 | 33) {
                            assert!(a < 30, "{mark:?} crosses the edge at {i}");
                        }
                    }
                }
                assert!(masks.insert(mask), "duplicate {mark:?} at {size}");
            }
        }
    }
}
