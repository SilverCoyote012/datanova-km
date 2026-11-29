# Usability test – DataNova Knowledge Management System

**Goal:** measure how easy, clear and useful the deployed prototype is for people who did not build it.
**Participants:** at least 5 people who are not members of the team (classmates, friends, family). They play the role of a DataNova employee.
**Duration:** about 15 minutes per person.
**Material:** the public link of the deployed app (Streamlit Cloud) and this form (it can be copied to Google Forms).

---

## Instructions for the moderator (team member)

1. Explain in one sentence: *"This is an internal tool where DataNova employees find and ask about company documents. We are testing the tool, not you."*
2. Do **not** help during the tasks. If the person is stuck for more than 2 minutes, mark the task as **not completed** and move on.
3. Measure the time of each task with a phone stopwatch (seconds).
4. Write down comments the person says out loud.
5. After the 5 tasks, the participant answers the SUS questionnaire and the two open questions alone.
6. Copy the answers to `sus_responses.csv` (one row per participant). Do not write names: use P1, P2, P3…

---

## Part 1 – Tasks

| # | Task (read it to the participant) | Completed if… | App page |
|---|---|---|---|
| T1 | "You want to know how many vacation days new employees get. Find the document that answers it." | Opens the *Vacation and Leave Policy* (id 4) | Search |
| T2 | "Ask the assistant what you should do if you receive a suspicious email." | Gets an answer based on the *Phishing Awareness Manual* (id 15) or the *Incident Response Procedure* (id 14), with the source shown | Chatbot |
| T3 | "Open the *Password Policy* and find two related documents that the system recommends." | Names two documents from the *Related documents* panel | Search / Document library |
| T4 | "Find out which area this text belongs to: *'All purchases of new laptops must be approved before buying them.'*" | Uses the classifier and reads the predicted area and its confidence | Classify a new document |
| T5 | "In the knowledge graph, find the Finance area and name one document connected to it." | Names any Finance document shown in the graph | Knowledge graph |

---

## Part 2 – System Usability Scale (SUS)

Answer each statement from **1 = Strongly disagree** to **5 = Strongly agree**.

| # | Statement |
|---|---|
| Q1 | I think that I would like to use this system frequently. |
| Q2 | I found the system unnecessarily complex. |
| Q3 | I thought the system was easy to use. |
| Q4 | I think that I would need the support of a technical person to be able to use this system. |
| Q5 | I found the various functions in this system were well integrated. |
| Q6 | I thought there was too much inconsistency in this system. |
| Q7 | I would imagine that most people would learn to use this system very quickly. |
| Q8 | I found the system very cumbersome to use. |
| Q9 | I felt very confident using the system. |
| Q10 | I needed to learn a lot of things before I could get going with this system. |

Source: Brooke, J. (1996). SUS: A "quick and dirty" usability scale.

---

## Part 3 – Open questions

1. What did you like most about the system?
2. What would you improve?

---

## How the results are analyzed

```
python evaluation/usability/analyze_sus.py
```

* **SUS score per participant:** odd items contribute `answer − 1`, even items contribute `5 − answer`; the sum (0–40) is multiplied by 2.5 → score from 0 to 100.
* **Interpretation** (Bangor, Kortum & Miller, 2008; Sauro, 2011): 68 is the average score of many studies; below 51 is poor, 51–68 is OK, 68–80.3 is good, above 80.3 is excellent.
* **Task success rate** per task and overall, and **average time** of the completed tasks.
* Results are saved in `evaluation/results/usability_metrics.json`.
