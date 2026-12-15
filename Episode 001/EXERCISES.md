# Exercises

1. **Try two prompts with different whitespace.** Compare their token IDs and verify both round trips recover the exact text.
2. **Run the decoder demo at temperatures 0.5 and 2.** Both distributions should sum to one. The largest probability should drop at the higher temperature.
3. **Inspect a masked attention row.** Future keys should receive probability zero and the visible positions should sum to one.
4. **Design a grounded answer test for a runbook assistant.** Include a current document, a conflicting stale document, and a query whose answer is missing.
