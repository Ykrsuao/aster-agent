// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
    use super::*;

    fn plain(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn mixed_hunks_use_old_numbers_for_deletions_and_new_numbers_after_insertions() {
        let p = Palette::new(false);
        let rows = diff_lines("--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,3 +10,4 @@ function\n keep\n-old_title\n+new_title\n+extra\n tail\n@@ -30 +31 @@\n-last\n+final", p);
        let text: Vec<_> = rows.iter().map(plain).collect();
        assert_eq!(
            text,
            [
                "src/main.rs",
                "  ⋯   lines 10 → 10 · function",
                "  10 │  keep",
                "  11 │ -old_title",
                "  11 │ +new_title",
                "  12 │ +extra",
                "  13 │  tail",
                "  ⋯   lines 30 → 31",
                "  30 │ -last",
                "  31 │ +final"
            ]
        );
        assert_eq!(rows[3].style.bg, Some(Color::Rgb(48, 28, 28)));
        assert_eq!(rows[4].style.bg, Some(Color::Rgb(24, 44, 29)));
        assert!(rows[4]
            .spans
            .iter()
            .all(|span| span.style.bg == rows[4].style.bg));
    }

    #[test]
    fn hunk_marker_is_centered_over_the_line_numbers_to_the_nearest_column() {
        for number in [1, 18, 123, 1234, 12345] {
            let rows = diff_lines(
                &format!("@@ -{number} +{number} @@\n-before\n+after"),
                Palette::new(false),
            );
            let heading = plain(&rows[0]);
            let numbered = plain(&rows[1]);
            let digits = number.to_string();
            let number_center = 2 * numbered.find(&digits).unwrap() + digits.len();
            let marker_center = 2 * heading.chars().position(|c| c == '⋯').unwrap() + 1;
            assert!(
                marker_center.abs_diff(number_center) <= 1,
                "{heading}\n{numbered}"
            );
            assert_eq!(heading.find("lines"), Some(digits.len().max(4) + 4));
        }
    }

    #[test]
    fn malformed_or_incomplete_diffs_keep_the_raw_text() {
        for text in [
            "+raw output\n-context",
            "@@ invalid @@\n+text",
            "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n only one",
            "@@ -1 +1 @@\n-not enough",
        ] {
            assert_eq!(
                diff_lines(text, Palette::new(false))
                    .iter()
                    .map(plain)
                    .collect::<Vec<_>>()
                    .join("\n"),
                text
            );
        }
    }

    #[test]
    fn new_files_and_monochrome_preserve_signs_and_reset_colors() {
        let rows = diff_lines(
            "--- /dev/null\n+++ b/中文.txt\n@@ -0,0 +1,2 @@\n+first\n+第二行",
            Palette::new(true),
        );
        assert_eq!(plain(&rows[0]), "中文.txt");
        assert_eq!(plain(&rows[2]), "   1 │ +first");
        assert_eq!(plain(&rows[3]), "   2 │ +第二行");
        assert!(rows.iter().all(|line| line.style.bg == Some(Color::Reset)));
    }
