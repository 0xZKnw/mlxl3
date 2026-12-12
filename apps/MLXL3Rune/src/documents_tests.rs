use super::*;

fn doc(id: &str, name: &str, text: &str) -> Document {
    Document {
        id: id.into(),
        project: "P".into(),
        file_name: name.into(),
        original_path: format!("/docs/{name}"),
        text: text.into(),
    }
}

#[test]
fn words_fold_case_and_accents_and_drop_single_characters() {
    let w = words("Élan, ÉLAN élan a 42 x9 l'été");
    assert_eq!(
        w.into_iter().collect::<Vec<_>>(),
        ["42", "elan", "ete", "x9"]
    );
    assert!(words("a b c . !").is_empty());
}

#[test]
fn passages_are_cut_by_pages_and_length_and_named_after_their_document() {
    let pdf = doc(
        "ab",
        "Report.PDF",
        "intro text\n[Page 2]\nsecond page\n[Page 0]\nstill two",
    );
    let ex: Vec<(String, Option<i64>, String)> = index(&[pdf])
        .into_iter()
        .map(|p| (p.excerpt.id, p.excerpt.page, p.excerpt.text))
        .collect();
    assert_eq!(
        ex,
        [
            ("AB-0".into(), None, "intro text\n".into()),
            (
                "AB-1".into(),
                Some(2),
                "second page\n[Page 0]\nstill two\n".into()
            )
        ]
    );
    // A text file keeps « [Page 2] » as text; a long line is cut at 1200 characters.
    let long = doc("cd", "a.txt", &format!("[Page 2]\n{}", "é".repeat(2500)));
    let cut: Vec<usize> = index(&[long])
        .iter()
        .map(|p| p.excerpt.text.chars().count())
        .collect();
    assert_eq!(cut, [1200, 1200, 110]);
}

#[test]
fn search_keeps_the_best_passages_and_ties_in_order() {
    let docs = [
        doc("1", "a.txt", "alpha beta"),
        doc("2", "b.txt", "alpha"),
        doc("3", "c.txt", "beta gamma alpha"),
    ];
    let ids = |q: &str, n: usize| {
        search(q, &docs, n)
            .into_iter()
            .map(|e| e.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(ids("alpha beta gamma", 5), ["3-0", "1-0", "2-0"]);
    assert_eq!(ids("alpha", 2), ["1-0", "2-0"]);
    assert_eq!(ids("alpha", 0), Vec::<String>::new());
    assert_eq!(ids("zzz", 5), Vec::<String>::new());
    assert_eq!(
        search(
            "alpha",
            &(0..20)
                .map(|i| doc(&i.to_string(), "x.txt", "alpha"))
                .collect::<Vec<_>>(),
            50
        )
        .len(),
        8,
        "eight at most"
    );
    let found = search("gamma", &docs, 5);
    assert_eq!(
        context(&found),
        "\n\n<document_excerpts>\n[3-0] c.txt\nbeta gamma alpha\n\n</document_excerpts>"
    );
    assert_eq!(context(&[]), "");
    let e = Excerpt {
        page: Some(3),
        ..found[0].clone()
    };
    assert_eq!(e.label(), "c.txt · p. 3");
    assert_eq!(Excerpt::from_json(&e.to_json()), Some(e.clone()));
    assert!(
        found[0].to_json().get("page").is_none(),
        "no page: the key is left out, as Swift encodes it"
    );
}

/// `MLXL3_DOCS_ORACLE=<dir>` with `cases.json` and the Swift oracle's `expected.json`
/// (`DocumentSearch` compiled from `WorkspaceFeatures.swift`).
#[test]
#[ignore]
fn swift_oracle() {
    let dir = std::path::PathBuf::from(std::env::var("MLXL3_DOCS_ORACLE").unwrap());
    let cases: Vec<Value> =
        serde_json::from_slice(&std::fs::read(dir.join("cases.json")).unwrap()).unwrap();
    let expected: Vec<Value> =
        serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), expected.len());
    let mut differences = 0;
    for (i, (c, e)) in cases.iter().zip(&expected).enumerate() {
        let docs: Vec<Document> = c["documents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| Document {
                id: d["id"].as_str().unwrap().into(),
                project: "P".into(),
                file_name: d["fileName"].as_str().unwrap().into(),
                original_path: "/x".into(),
                text: d["text"].as_str().unwrap().into(),
            })
            .collect();
        let q = c["query"].as_str().unwrap();
        let limit = c["limit"].as_u64().unwrap() as usize;
        let mine = |list: Vec<Excerpt>| {
            Value::Array(list.into_iter().map(|e| json!({"id": e.id, "documentID": e.document, "fileName": e.file_name, "page": e.page, "text": e.text})).collect())
        };
        let w: BTreeSet<String> = e["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let found = search(q, &docs, limit);
        let checks = [
            ("words", words(q) == w),
            (
                "index",
                mine(index(&docs).into_iter().map(|p| p.excerpt).collect()) == e["index"],
            ),
            ("search", mine(found.clone()) == e["search"]),
            ("context", context(&found) == e["context"].as_str().unwrap()),
        ];
        for (what, ok) in checks {
            if !ok {
                differences += 1;
                if differences <= 3 {
                    let m = mine(index(&docs).into_iter().map(|p| p.excerpt).collect());
                    let (ma, sa) = (m.as_array().unwrap(), e["index"].as_array().unwrap());
                    let at = (0..ma.len().max(sa.len())).find(|k| ma.get(*k) != sa.get(*k));
                    eprintln!(
                        "case {i} {what}: {} vs {} passages, first difference {at:?}\nmine  {:?}\nswift {:?}",
                        ma.len(),
                        sa.len(),
                        at.and_then(|k| ma.get(k)),
                        at.and_then(|k| sa.get(k))
                    );
                }
            }
        }
    }
    eprintln!("{} cases, {differences} differences", cases.len());
    assert_eq!(differences, 0);
}
