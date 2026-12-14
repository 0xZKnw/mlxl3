use serde_json::{Value, json};

use super::*;

#[test]
fn links_open_a_repository_and_refuse_the_rest() {
    assert_eq!(
        parse("trellis://models/download?repo=Qwen/Qwen3-8B"),
        Ok(Link {
            repo: "Qwen/Qwen3-8B".into(),
            revision: None
        })
    );
    assert_eq!(
        parse("MLXL3://MODELS/download?revision=4.0bpw&repo=a/b"),
        Ok(Link {
            repo: "a/b".into(),
            revision: Some("4.0bpw".into())
        })
    );
    assert_eq!(
        parse("TrElLiS://MODELS/download?repo=a%2Fb"),
        parse("mlxl3://models/download?repo=a/b")
    );
    assert_eq!(
        parse("trellis2://models/download?repo=a/b"),
        Err(Failure::UnsupportedAction)
    );
    assert_eq!(
        parse("mlxl3://models/download?repo=a%2Fb"),
        Ok(Link {
            repo: "a/b".into(),
            revision: None
        })
    );
    assert_eq!(
        parse("mlxl3://models/download?repo=a/b&repo=c/d"),
        Err(Failure::InvalidParameter("repo".into()))
    );
    assert_eq!(
        parse("mlxl3://models/download?repo"),
        Err(Failure::InvalidParameter("repo".into()))
    );
    assert_eq!(
        parse("trellis://models/download?repo=a/b&token=x"),
        Err(Failure::InvalidParameter("token".into()))
    );
    assert_eq!(
        parse("mlxl3://models/download"),
        Err(Failure::MissingRepository)
    );
    assert_eq!(
        parse("mlxl3://models/download?repo="),
        Err(Failure::MissingRepository)
    );
    assert_eq!(
        parse("mlxl3://models/download?repo=a/b/c"),
        Err(Failure::InvalidRepository)
    );
    assert_eq!(
        parse("mlxl3://models/download?repo=a/b&revision=feature/x"),
        Err(Failure::InvalidRevision)
    );
    for bad in [
        "mlxl3://models/download/?repo=a/b",
        "mlxl3://user@models/download?repo=a/b",
        "mlxl3://models:80/download?repo=a/b",
        "mlxl3://models/download?repo=a/b#x",
        "http://models/download?repo=a/b",
        "mlxl3:models/download?repo=a/b",
    ] {
        assert_eq!(parse(bad), Err(Failure::UnsupportedAction), "{bad}");
    }
    assert_eq!(
        parse(&format!(
            "mlxl3://models/download?repo=a/b&x={}",
            "y".repeat(500)
        )),
        Err(Failure::TooLong)
    );
    // Foundation encodes a component with a character it refuses instead of refusing the link.
    assert_eq!(
        parse("mlxl3://models/download?repo=a b"),
        Err(Failure::InvalidRepository)
    );
    assert_eq!(
        parse("mlxl3://models/download?re%70o=a/b&x=é"),
        Err(Failure::InvalidParameter("re%70o".into()))
    );
    assert_eq!(
        parse("mlxl3://models:/download?repo=a/b"),
        Ok(Link {
            repo: "a/b".into(),
            revision: None
        }),
        "an empty port is no port"
    );
    assert_eq!(
        parse("mlxl3://mo%64els/download?repo=a/b"),
        Ok(Link {
            repo: "a/b".into(),
            revision: None
        })
    );
    assert_eq!(
        parse("mlxl3://models/download?%FF=1"),
        Err(Failure::InvalidParameter(String::new()))
    );
    assert_eq!(
        parse("mlxl3://mod els/download?repo=a/b"),
        Err(Failure::UnsupportedAction)
    );
    // Encoding can push a link past the limit.
    assert_eq!(
        parse(&format!(
            "mlxl3://models/download?repo=a/b&x={}",
            "é".repeat(200)
        )),
        Err(Failure::TooLong)
    );
    assert!(
        valid_revision("0123456789abcdef0123456789ABCDEF01234567")
            && !valid_revision("-main")
            && valid_repository(&format!("a/{}", "x".repeat(96)))
    );
    assert_eq!(
        Failure::InvalidParameter(format!("é{}", "x".repeat(40))).message(),
        crate::i18n::ls(
            format!("Paramètre de lien refusé : ?{}.", "x".repeat(31)),
            format!("Link parameter refused: ?{}.", "x".repeat(31))
        )
    );
    assert_eq!(
        (
            support(&[]),
            support(&[Some(false), None]),
            support(&[Some(false)])
        ),
        (
            Support::NoCheckpoint,
            Support::Supported,
            Support::UnsupportedArchitecture
        )
    );
    assert!(
        refusal(Support::Supported, "a/b").is_none()
            && refusal(Support::NoCheckpoint, "a/b")
                .unwrap()
                .contains("a/b")
    );
}

/// `MLXL3_LINK_ORACLE`: `cases.jsonl` and the answers of `HubDeepLink.swift` in `swift.jsonl`.
#[test]
#[ignore = "needs MLXL3_LINK_ORACLE (cases.jsonl + swift.jsonl from HubDeepLink.swift)"]
fn swift_oracle() {
    let dir =
        std::path::PathBuf::from(std::env::var("MLXL3_LINK_ORACLE").expect("MLXL3_LINK_ORACLE"));
    let cases = std::fs::read_to_string(dir.join("cases.jsonl")).unwrap();
    let answers = std::fs::read_to_string(dir.join("swift.jsonl")).unwrap();
    crate::i18n::set_french(false);
    let (mut n, mut bad) = (0, Vec::new());
    for (case, answer) in cases.lines().zip(answers.lines()) {
        let text: String = serde_json::from_str(case).unwrap();
        let swift: Value = serde_json::from_str(answer).unwrap();
        let ours = match parse(&text) {
            Ok(link) => json!({"repo": link.repo, "revision": link.revision}),
            Err(f) => {
                let (kind, name) = match &f {
                    Failure::UnsupportedAction => ("unsupported", None),
                    Failure::TooLong => ("long", None),
                    Failure::InvalidParameter(n) => ("param", Some(n.clone())),
                    Failure::MissingRepository => ("missing", None),
                    Failure::InvalidRepository => ("repo", None),
                    Failure::InvalidRevision => ("revision", None),
                };
                let mut v = json!({"err": kind, "message": f.message()});
                if let Some(n) = name {
                    v["name"] = json!(n)
                }
                v
            }
        };
        n += 1;
        if ours != swift {
            bad.push(format!("{text:?}\n  swift {swift}\n  rune  {ours}"))
        }
    }
    assert!(n >= 6000, "{n} cases");
    assert!(
        bad.is_empty(),
        "{} of {n} differ:\n{}",
        bad.len(),
        bad.iter().take(25).cloned().collect::<Vec<_>>().join("\n")
    );
}
