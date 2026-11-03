Written 1 Nov 2026

Labelling rubric



Each label is about one resume and one posting. Judge only what is written in the resume text, not what the person might be able to learn.



2 = good fit. The resume shows most of the posting’s required skills, and at least one of them is shown in real work (a project, job or internship), not just listed.

1 = partial fit. The resume shows some required skills but misses an important one, or the skills are only listed with no evidence of use.

0 = not a fit. The resume shows few or none of the required skills, or the field is clearly different.



Rules for both labellers:



Label each posting separately, without looking at the model’s scores.

Label A and label B work alone and don’t discuss pairs until both sheets are finished.

Do not use school, employer or place to decide. Skills and evidence only.

If unsure between two labels, pick the lower one.



Success rule (fixed before any labelling)



Labels are usable only if the two labellers agree. Weighted Cohen’s kappa between labels\_a and labels\_b must be at least 0.6. Below that, fix the rubric and relabel, and do not run the model results yet.

Disagreements are settled by a third person, or by discussion, and the final label is saved in a separate file. The original sheets stay unchanged.

Metric: NDCG@5 per posting, averaged over postings, using the final labels.

Baselines: random ranking (average of 100 shuffles) and a simple keyword-overlap ranking.

Pass: the pipeline’s mean NDCG@5 beats both baselines, and the 95% bootstrap interval of its difference from each baseline stays above zero.

Fail: it does not beat random.

Inconclusive: it beats random but not keyword overlap, or the interval includes zero. Report it as inconclusive and do not call it a success.

Report all results, including bad ones, with the number of postings and resumes used.



Two cautions. With very few resumes the interval will be wide, so say honestly how many pairs you have. And do not change any number above after you have seen the results.

