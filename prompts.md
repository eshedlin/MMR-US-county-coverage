# Prompt library

Prompts that were run on this project's data, with what came back and how the output was checked.
Each entry follows the seven-part template from my bootcamp (lesson 0.2d) and the
[output checklist](https://github.com/eshedlin/data-analyst-bootcamp/blob/main/notes/output-checklist.md).

## 1. Lowest state median county MMR coverage, 2024-25 (8 December 2026)

**Files given to the tool:** `mmr_data_us_counties_v2.csv` and `mmr_data_sources_v2.csv` (JHU CSSE, downloaded by `get_data.py`).

**Prompt (original Hebrew, one phrase about the audience generalised):**

```text
המטרה: עבור מצגת, לבדוק באילו מדינות החציון כיסוי MMR במחוזות 24-25 הכי נמוך לפי הקובץ המצורף.
הגדרות:
כיסוי MMR - שתי מנות ומעלה, לבדוק אם יש מספיק מידע לפלח לפי מספר החיסונים מ-0 ועד מלא.
מונה - מספר הילדים במחוז עם כיסוי (לפי ההגדרות), מכנה - סה"כ ילדים מדווחים במערכות החינוך במחוז.

עבוד רק מהקובץ ואם אין מספיק מידע, הנתונים לא תקינים או יש בעיות אחרות, אל תייצר כלום, תכתוב מה הבעיות ותציע אפשרויות למה ניתן לעשות.

תחשב בקוד ותסביר למה בחרת אותו ואת שיטות החישוב והניתוח
הנתונים צריכים להופיע בטבלה שבה השורות זה המחוזות והעמודות הן מדינה, מונה, מכנה, אחוז\שיעור כיסוי מחושב לכל מחוז עם מספר אחד אחרי הנקודה העשרונית

תנסה לחשוב ולהציג הסברים אלטרנטיביים לתוצאות ותן פירוט לגבי למה

תעבוד רק לפי הקובץ המצורף וההגדרות
```

**Method score before running:** 4.5 of 7 template parts.
Strong: the "if there are problems, produce nothing and list them" rule, and an explicit dose definition.
Missing: a "describe the files and stop" round, the exact population (kindergarten or all grades), and a state-level table
(the question is about states, the requested table is by county).

**What came back:** the tool stopped without computing, as instructed, and reported:
- the files hold rates only, no numerators, denominators or counts by number of doses;
- Virginia's rate is full-series compliance, not 2-dose MMR;
- populations and units differ (kindergarten in most states, ages 5-6 by health region in Alaska, counties under 100 kindergartners suppressed in Utah);
- six states have no 2024-25 value (AR, DE, GA, MT absent; WV, WY empty).

It proposed an unweighted median of county rates, restricted to states whose definition matches, with counts of included counties.

**Verification:** every reported figure and claim was re-checked in code against both files (2,835 rows; 2,719 values and 116 empty
in 2024-25; 44 states plus DC). Not mentioned by the tool: 221 FIPS codes have 4 digits (leading zero lost), which breaks joins.

**Output checklist:** the comparability trap (question 2) was caught, by the tool, thanks to the dose definition.
Lesson for next time: when a tool reports problems, check at least one of them yourself (question 6).

**Next version of the prompt:** add a second table (rows = states, columns = median coverage, number of counties),
state the population as kindergarten, and open with "describe both files and stop".
