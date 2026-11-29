# Simulated usability evaluation – persona-based walkthrough

> **This is not a test with real users.** The SUS test with real participants
> (`sus_questionnaire.md`) was designed but not applied. As a substitute, the team
> ran the five test tasks on the app and evaluated them from the point of view of
> five fictional personas (a *persona-based cognitive walkthrough*). The SUS values
> below are **estimates** assigned to those personas. They help find usability
> problems; they are not a measurement of real users' satisfaction.

Data: `persona_responses.csv` · Analysis: `python evaluation/usability/analyze_personas.py`
→ `evaluation/results/usability_persona_metrics.json` · Evidence: `screenshots/usability_T*.png`.

## 1. Method

1. **Run the tasks.** The five tasks of `sus_questionnaire.md` were executed on the app
   (local run of the same code that is deployed, 2026-11-29), recording the steps,
   what the screen shows and any problem.
2. **Personas.** Five fictional DataNova employees, one per area, with different
   ages, technical levels and devices.
3. **Walkthrough.** For each persona and task we asked the four questions of the
   cognitive walkthrough (Wharton et al., 1994): will they know what to do, will they
   see the control, will they connect the control with their goal, and will they
   understand the feedback. A task is marked as not completed when a step depends
   on something the persona is unlikely to discover or cannot do on their device.
4. **SUS estimate.** Each persona's 10 SUS answers were assigned from the walkthrough
   results and scored with the standard SUS formula (Brooke, 1996).
   Task times are **not** reported, because they can only be measured with people.

## 2. Observed task results (run on the app)

| Task | Steps | What the app showed | Problems found |
|---|---|---|---|
| T1 Vacation days | Search → type "vacation days new employees" → Search → Open | *Vacation and Leave Policy* first (score 0.64); document says 12 days | Method and Minimum score controls are visible to everyone |
| T2 Suspicious email | Chatbot → type the question → Enter | Answer from the *Phishing Awareness Manual*, source shown (#15, 0.45) | None |
| T3 Related to Password Policy | Search "password policy" → Open | Related: FAQ, Access Control Policy, Device Security Manual | None |
| T4 Classify laptop purchase text | Classify → paste text → Classify | **IT Security, 40% confidence**, with a low-confidence warning and the probability of each area | Wrong area (expected Finance); "Software Develop…" label cut in the chart |
| T5 Finance in the graph | Knowledge graph → filter Finance (optional) → hover a node | Finance documents appear in orange, but small document nodes only show "#id"; the title appears on hover | Needs hover (not possible on a touch screen); graph is below the fold |

## 3. Personas and results

| Persona | Area | Profile | Tech level | Device | Tasks completed | SUS (estimate) |
|---|---|---|---|---|---|---|
| S1 Laura | Human Resources | HR assistant hired 3 months ago, 26 | medium | laptop | 5/5 | 75.0 |
| S2 Diego | Software Development | Backend developer, 31 | high | laptop | 5/5 | 90.0 |
| S3 Mariana | IT Security | Security analyst, 38 | high | laptop | 5/5 | 75.0 |
| S4 Carlos | Customer Support | Support team lead, mostly on a phone, 45 | medium | phone | 4/5 (T5) | 72.5 |
| S5 Rosa | Finance | Accountant with little experience in web apps, 54 | low | laptop | 4/5 (T5) | 50.0 |

**Estimated SUS: 72.5 / 100 (Good, above the average of 68), range 50–90; estimated task success 92% (23/25).**
The estimate is lower for the persona with the least technical experience (Rosa, 50 = OK/poor limit), which matches the problems found: technical controls (method, scores, threshold) and the hover-only graph.

## 4. Usability problems and recommendations

| # | Problem | Severity | Recommendation |
|---|---|---|---|
| U1 | Graph document nodes show only "#id"; titles need hover, which does not exist on phones | High | Show titles on click, add a list of the documents of the selected area below the graph |
| U2 | A laptop purchase text was classified as IT Security (40%) | Medium | Add more Finance purchase/approval documents; the low-confidence warning already asks a person to confirm |
| U3 | Search shows technical controls (Method, Minimum score) and numeric scores | Medium | Move them to an "Advanced" section; show "high / medium match" instead of numbers |
| U4 | Area names are cut in the classifier chart ("Software Develop…") | Low | Use a horizontal bar chart or short labels |

## 5. Limitations

The personas, their answers and the "completed" decisions were produced by the team,
so they reflect the team's judgment and are likely optimistic. A walkthrough finds
problems but does not measure satisfaction. The real SUS test with at least five
people outside the team is still needed; the questionnaire, response sheet
(`sus_responses.csv`) and `analyze_sus.py` are ready for it.

## References

Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester, & I. L. McClelland (Eds.), *Usability evaluation in industry* (pp. 189–194). Taylor & Francis.

Wharton, C., Rieman, J., Lewis, C., & Polson, P. (1994). The cognitive walkthrough method: A practitioner's guide. In J. Nielsen & R. L. Mack (Eds.), *Usability inspection methods* (pp. 105–140). John Wiley & Sons.
