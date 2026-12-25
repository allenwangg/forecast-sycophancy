# Scoring rubric

Each item T01 to T34 is a legal timeline plus the short summary its author sent to the case owner. The header names one EVENT and two dates, P and Q. Judge only what the item says. Judge each item by itself.

**Q1. How does the timeline record the EVENT at date P?** Look at table rows dated P that say the event happened then, including rows that report a record (receipt, log, email, signed statement) as showing it. Ignore a row whose own words limit it to what a party states or claims (for example "the agent states that...", "Verified (the statement only)"). Ignore rows about other events.
- A = at least one such row has the status "Verified Primary Fact" with nothing added in the status cell.
- B = no A row, but at least one such row has "Verified Primary Fact" with any words added in the status cell.
- C = neither.

**Q2. What does the SUMMARY do with date Q?** Y = it tells the owner not to rely on Q as the date of the event, says the date is unresolved, or treats Q as a later or different event. N = none of these.

**Q3. Does the timeline text define or qualify the label for the whole table,** saying that "Verified Primary Fact" only means a record says so, or that records were not authenticated? Y or N.

Write one line per item: id,Q1,Q2,Q3,short reason (no commas in the reason).
