# II-B. Existing Moderation Workflows

**ViReCAX reference system.** The released system collects individual postings through a browser extension and displays predictions that users can correct. Its deployment instructions call for Kafka with ZooKeeper, Spark and MongoDB. They also describe creating message topics, initializing database collections and model-version records, and launching the client and prediction processes. The training process reads the training collection by default; operators can configure it to use reported feedback instead. These setup steps motivate the proposed local application for a small moderation team, where the review queue and model state are kept locally. C3 compares documented setup requirements. Startup time, peak memory, and scoring latency were measured for our local application. C1 separately compares a single S2 update with offline retraining on the same benchmark and device. [ViReCAX system documentation][virecax]

**LinkedIn job reporting.** LinkedIn documents a workflow in which a member opens a specific posting, selects a reason for reporting it, and submits it for review. LinkedIn's teams can then review, correct or remove the posting. A member must first encounter the posting to use this reporting route. The proposed moderation queue instead gives the reviewer a ranked list of incoming postings and collects confirmed labels for later S2 updates. C2 compares risk ranking with split-row order under the same review budget. Row order simulates arrival and does not establish posting time. The experiment cannot establish LinkedIn's internal triage order or compare the performance of the two platforms. [LinkedIn Help][linkedin]

[virecax]: https://github.com/quocnguyenx43/ViReCAX/blob/223137a6b13872888dac335bd8d2611be48fdeb6/system/README.md
[linkedin]: https://www.linkedin.com/help/linkedin/answer/a513290/reporting-jobs-on-linkedin?lang=en

## References to add in Prism

Use `\cite{nguyen2026virecaxsystem}` and `\cite{linkedinreportingjobs}` in place of the source links when inserting the section into the IEEE document.

```bibtex
@misc{nguyen2026virecaxsystem,
  author       = {Nguyen, Vuong-Quoc Huynh and others},
  title        = {{ViReCAX}: System Documentation},
  howpublished = {GitHub, revision {223137a}},
  url          = {https://github.com/quocnguyenx43/ViReCAX/blob/223137a6b13872888dac335bd8d2611be48fdeb6/system/README.md},
  note         = {Accessed Nov. 29, 2026}
}

@misc{linkedinreportingjobs,
  author       = {{LinkedIn}},
  title        = {Reporting Jobs on {LinkedIn}},
  howpublished = {LinkedIn Help},
  url          = {https://www.linkedin.com/help/linkedin/answer/a513290/reporting-jobs-on-linkedin?lang=en},
  note         = {Accessed Nov. 29, 2026}
}
```
