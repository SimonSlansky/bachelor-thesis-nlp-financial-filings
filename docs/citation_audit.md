# Citation audit of the bachelor’s thesis

**6 December 2026 · 57-page edition · References on pp. 45–46**

The main literature review is supported. I found no reversed empirical result or invented article. I would revise the dictionary record and narrow several statements before submission. Some evidence comes from manuscripts or abstracts, so this audit cannot certify identical wording and results in every final journal edition.

## What to change first

| Thesis location | Finding | Suggested replacement or action |
|---|---|---|
| pp. 22, 46 · `loughran_mcdonald_2025` | The reference uses 2025, the last year covered, alongside a March 2026 update. The [official page](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) identifies the host as the Software Repository for Accounting and Finance. The attribution to “Securities Research Initiative” is unsupported there. | Use **Loughran, T., & McDonald, B. (2026). *Loughran–McDonald Master Dictionary, 1993–2025* (March 2026 update) [Data set]. University of Notre Dame, Software Repository for Accounting and Finance.** Keep the URL. Change the record date and let the in-text year update automatically. The internal key can stay. |
| p. 17 · Data, §2.2 | The blanket statement that an annual 10-K provides the full discussion overlooks exemptions. The quarterly rule concerns material changes. The pilot is separate evidence. | “For registrants subject to the requirement, Form 10-K provides the annual risk-factor discussion. Form 10-Q requires disclosure of material changes from the risks previously described in the annual filing.” Cite [10-K, Part I, Item 1A, p. 11](https://www.sec.gov/files/form10-k.pdf) and [10-Q, Part II, Item 1A, p. 7](https://www.sec.gov/files/form10-q.pdf). The downloaded 2014 10-K, p. 8, also gives the exemption. Retain the pilot cross-reference. |
| p. 20 · Data, §2.4.2 | “Exists only” turns a compliance date into a claim about every filing. The 2023 rule addresses Item 1C. Item 1B has distinct eligibility and comment conditions. | “Item 1B applies only under certain conditions. The SEC required the new Item 1C disclosures for fiscal years ending on or after 15 December 2023.” Cite the downloaded Form 10-K, p. 8, for 1B and [Release 33-11216, pp. 107 and 186](https://www.sec.gov/files/rules/final/2023/33-11216.pdf) for 1C. This also removes the double parentheses. |
| p. 26 · Methodology, controls | Campbell’s RET covers 12 months ending three months after fiscal year-end. It can extend beyond filing. “Past returns” implies closer alignment with the thesis’s strictly pre-filing window. Kogan supports volatility persistence only. | “Campbell et al. (2014) also include size, book-to-market, stock returns and leverage, although their return window differs from mine.” Place Kogan directly after “Prior volatility predicts subsequent volatility.” Present the possible effect on disclosure length as your reasoning. |
| p. 34 · Results, Delta | A public announcement proves availability. It cannot establish what investors knew. | “Delta had already announced the suspension on 31 January (Delta Air Lines, 2020a).” Preserve the distinction between announcement and the later cessation of service. |
| p. 57 · Appendix C | The local citation file and README identify 1.1. The local checkout has only tag v1.0 and contains uncommitted changes, including analysis code and a data file. The public URL could not be independently inspected. | Cite the accompanying 1.1 archive explicitly. When publishing, add a permalink to the exact matching release or commit. Keep the repository homepage as a secondary link. No public release was created or changed in this audit. |

## Smaller improvements

- **p. 15 and p. 17.** Give a source note for [SEC Company Facts and Submissions](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), the [ticker list](https://www.sec.gov/files/company_tickers.json) and Yahoo Finance adjusted closes via yfinance. The frozen list is represented by `data/cik_map.csv` in the replication directory. The date in `universe_meta.json` derives from file modification time. Prefer “The project preserves the ticker–CIK mapping in SEC file order” over implying that a dated raw JSON file was inspected. The rebuild requirements pin yfinance 1.7.0 and the price code uses auto-adjustment. Those files do not establish the original download date or software version by themselves.
- **p. 17.** Fama and French explicitly explain the different meaning of leverage. End the attribution there. Identify SIC 6000–6999 and the broader argument about balance sheets as the thesis’s implementation and rationale.
- **p. 18.** A closer description of Chychyla and Kogan is “A single accounting variable can map to several XBRL concepts.” Their example concerns depreciation. The net income and cash-flow substitutions are the author’s choices. Keep the existing appendix comparison.
- **p. 20.** The SEC API footnote identifies the correct endpoint. Add [Accessing EDGAR Data, Fair Access](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data) for the declared user agent and 10 requests per second. Code sets the header and a 0.15-second delay. Without complete request logs, prefer “The downloader was configured to identify itself and throttle requests” over claiming every request stayed below the limit.
- **p. 23.** Extend the locator to “General Instruction G(2), Note 2” for the electronic exhibit provision. Retain the historical edition when describing that instruction.
- **pp. 25 and 27.** The one-year comparison is sound. For additional precision, distinguish Campbell’s abnormal-return volatility, Kogan’s MD&A-based prediction and Loughran–McDonald’s factor-model residual volatility. Campbell tests both total words and keywords. The thesis uses total words.
- **pp. 31, 40 and 52.** Cite Webb immediately after the first mention of the weights on p. 31 too. Move Holm beside “Holm-adjusted” on p. 52. The number of draws, choice of cluster, ten-test family and directional decision rules belong to this thesis.
- **pp. 45–46.** If strict APA 7 is required, use year-first dates for the Delta entries, e.g. “(2020a, January 31)”. The rendered suffixes already match the correct documents. Add the proceedings publisher, Association for Computational Linguistics, to [Kogan et al.](https://aclanthology.org/N09-1031/). Use the full bilingual journal name for [Webb](https://doi.org/10.1111/caje.12661) if following the publisher record. Label the dictionary as a data set and the replication materials as code and data. These are presentation improvements. No institutional style ruling is assumed.

## Evidence register

Thesis numbers are PDF pages. Source numbers below count from the first page of each **downloaded PDF**, including cover sheets. These are audit locators, not page numbers to copy into citations to different editions. Each row covers every use of that work. Exact LaTeX locations and source links follow.

| Source | Thesis pp. | Source evidence and assessment |
|---|---|---|
| Campbell et al. (2014) | 8, 10, 11, 25, 26, 27, 28 | October 2012 manuscript pp. 2, 16, 19, 26–30, 49. Risk level and type, beta, idiosyncratic risk, spreads and value are supported. Log total words and log keywords are separate measures. P. 26 confirms the total-word substitution. The 250-trading-day window starts two trading days after release. Clarify RET as above. |
| Kravet & Muslu (2013) | 8, 10, 13, 28 | PDF p. 1, abstract. Annual disclosure changes track changes in volatility and volume around and after filing. Revision dispersion is measured around filing. Firm deviations from industry-year patterns yield weaker results. No inference of intentional omission follows. |
| Dyer et al. (2017) | 8, 11, 28 | August 2017 manuscript p. 1. The period, length, boilerplate, redundancy, retained language and three principal topics all match. The study concerns complete 10-K reports. |
| Bao & Datta (2014) | 10 | [Published abstract and record](https://ideas.repec.org/a/inm/ormnsc/v60y2014i6p1371-1391.html). The LDA variant, 10-K application, roughly two-thirds insignificant and both directions among informative categories are explicit. No matching downloaded full text. |
| Cazier et al. (2021) | 11, 28 | December 2019 manuscript pp. 2, 7–8 and published abstract. Both review channels and subsequent peer borrowing are supported. The detailed measures differ between court decisions and SEC comment letters. Avoid implying that every measure was significant in both settings. |
| Loughran & McDonald (2011) | 12, 22, 25, 27, 28 | Forthcoming manuscript pp. 1, 13–15, 23–25, 42, Table VI. Financial misclassification, imprecision and legal vocabulary are supported. For volatility, proportional uncertainty has t = 8.34 and litigious t = −0.23. With TF-IDF the corresponding values are 8.95 and 10.10. The table uses a 252-day horizon excluding the first five days. Current list counts belong to the separate dataset. |
| Loughran & McDonald (2016) | 12 | May 2016 manuscript pp. 1, 34 onward, §6. Direct support for implementation and measurement difficulties. The warning against overinterpretation is reasonable synthesis. |
| Hope et al. (2016) | 12, 28 twice | Repository copy pp. 3–4. Specificity reflects detail conditional on disclosure. Market response and analysts’ risk assessment are supported. Density is a different measure, as the thesis acknowledges. |
| Hoberg & Phillips (2016) | 13, 44 | Manuscript pp. 2–3, 6. Annual product-description similarity and distinct competitor sets support the proposed alternative peer definition. Its effect on H3 remains a proposal. |
| Brown & Tucker (2011) | 13 | December 2010 manuscript pp. 2, 13–14. Economic changes, price response and mechanical document-length adjustment are all present. The thesis correctly distinguishes comparisons over time from comparisons across firms. |
| Fama & French (1992) | 17 | Journal PDF p. 3, printed p. 429, §I.A. The financial-firm exclusion and leverage rationale are explicit. See scope note above. |
| Chychyla & Kogan (2015) | 18 | January 2014 manuscript pp. 25–27, §§4.3.4–5. One-to-many mapping, extensions and wrong concepts support the general issue. No endorsement of this thesis’s fallback choices. |
| SEC (2023) | 20 | Final rule pp. 107, 177, 186. Compliance date and new Item 1C confirmed. Distinguish Item 1B and avoid an absolute claim about early appearances. |
| Loughran–McDonald dictionary | 22 | Official release page and local CSV. The positive and negative code convention is correct. Counts verified below. Correct the release date and host attribution. |
| SEC (2014) | 23 | Downloaded SEC 1673 (11-14), p. 2, G(2) and Note 2. Parts I and II may incorporate qualifying annual-report content. Note 2 links electronic incorporation to exhibit filing. |
| Kogan et al. (2009) | 25, 26 | Conference PDF pp. 1, 3–4, printed pp. 272, 274–275. MD&A, previous and following twelve months, and predictive value of prior volatility are explicit. The paper does not establish why managers write longer sections. |
| Kronmal (1993) | 28 | Journal PDF pp. 1, 13, printed pp. 379, 391. Supports caution about ratio regression. The log-length control and count sensitivity test are the thesis’s choices. |
| Cameron et al. (2011) | 31 | [Journal abstract](https://doi.org/10.1198/jbes.2010.07136) and [authors’ manuscript](https://cameron.econ.ucdavis.edu/research/CGM_twoway_ALL_13may2008.pdf), abstract. Supports non-nested two-way clustering. No local full text. |
| Petersen (2009) | 31 | May 2006 manuscript pp. 25–26. Direct discussion of firm and time dependence, two-dimensional clustering and finite-cluster limitations. |
| Cameron et al. (2008) | 31 | January 2007 working paper pp. 2, 4. Conventional tests can overreject with few clusters. This supports the caution, without validating the exact two-way design or guaranteeing bootstrap performance. |
| Delta Air Lines (2020a) | 34 | January 31 announcement, opening paragraphs. Public notice of planned suspension confirmed. Revise the claim about knowledge. |
| Delta Air Lines (2020b) | 33–34 | FY2019 10-K, Item 1A, contagious illness discussion, search “Wuhan”. Cessation and potential demand loss are explicit. [EDGAR index](https://www.sec.gov/Archives/edgar/data/27904/000002790420000004/0000027904-20-000004-index.html) confirms February 13 as filing date despite February 12 acceptance. |
| Delta Air Lines (2020c) | 34 | March 10 announcement, Capacity and Balance Sheet and Cash Flow sections. Capacity reductions relative to plan and cash measures are explicit. |
| Delta Air Lines (2021) | 34 | FY2020 10-K, Item 1 business overview, search “entire network”. Restrictions, lower demand and network-wide impact are explicit. Date and accession match the local filing manifest. |
| Davis et al. (2020) | 34 | [NBER Working Paper 27867](https://www.nber.org/papers/w27867), abstract. Pre-pandemic risk sections and stock reactions to COVID news are explicit. This concerns returns, distinct from this thesis’s volatility outcome. No matching local full text. |
| Webb (2023) | 40, also named on 31 | Downloaded Queen’s Working Paper 1315 (2013), pp. 11–12, §3.1. Symmetric equiprobable six-point weights confirmed. The 2023 journal record is a later version. The code specifies Webb weights by fiscal year. |
| Holm (1979) | 52 | Journal PDF pp. 1–3, printed pp. 65–66 after cover. The ordered step-down procedure matches the adjustment. The ten tests are a study design decision. The local historical Crossref candidate is a different 1987 article. Do not import its DOI. |
| Slánský (2026) | 57 | Local CITATION.cff, README, three input files and scripts agree with the description of revision 1.1. The cited public version remains unverified. |

## Independent checks

- The 45 citation commands contain 48 source mentions across 28 references. All 28 appear in the rendered bibliography. The other 13 records in the 41-entry BibTeX database stay out of the PDF. The bibliography’s 19 distinct DOI targets and eight other URLs match their source fields. Holm has no link. Matching PDF annotations to records does not prove that every publisher serves full text.
- I used 18 downloaded PDFs, including the historical SEC form, and checked 10 other sources through online records, primary documents, or local data and code. I compared article metadata with title pages, the project’s saved Crossref records and targeted publication records. Earlier online-first years do not by themselves invalidate the journal issue years. The downloaded Campbell, Cazier, Chychyla–Kogan, Petersen, Webb and Cameron (2008) manuscripts in particular predate the cited issues. For final-edition certainty, obtain the versions of record for manuscript-only details, especially the Campbell variable definitions, Loughran–McDonald Table VI and Webb weights. Verify the exact public replication snapshot separately.
- The dictionary has 297 positive-coded uncertainty entries, 903 litigious entries and zero overlap. The local CSV SHA-256 equals the README value, `e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d`. The historical article and the current file serve different purposes.
- The pilot file `data/diagnostics/text_availability.csv` in the replication directory gives 44/44 annual and 47/90 quarterly substantive sections (52.2%). Those are sample results.
- I retokenised Delta’s stored Item 1A texts. For FY2018, FY2019 and FY2020 respectively, the counts were 5,405, 5,851 and 8,133. Uncertainty plus litigious matches were 164 + 60, 174 + 78 and 243 + 79. The three table rows agree with the frozen panel. Using 23 adjusted closes from 18 February through 19 March 2020 gives a Delta return of −63.115%. The sample standard deviations of 22 log returns multiplied by √252 give 144.702% for Delta and 79.282% for SPY. Keep the table’s calculation note. These figures are not quotations from Delta.
- I checked the Holm implementation in `scripts/omission.py` and the Webb configuration in `scripts/regressions.py` in the replication directory. I did not rerun every regression, validate every original filing or independently audit all historical requests. No thesis or replication files were edited.

## Citation locations and source files

The links use the actual targets embedded in the thesis bibliography. File and line numbers refer to the LaTeX source under `tex/`. Article filenames refer to `docs/articles/`.

| Bibliography key | Source locations | Evidence file or route |
|---|---|---|
| [campbell2014](https://doi.org/10.1007/s11142-013-9258-3) | uvod L23, 02_literature_review L24, 02_literature_review L64, 04_methodology L65, 04_methodology L92, 04_methodology L108, 04_methodology L166 | The Information Content of Mandatory Risk Factor Disclosures in Corporate Filings.pdf |
| [kravet2013](https://doi.org/10.1007/s11142-013-9228-9) | uvod L24, 02_literature_review L32, 02_literature_review L155, 04_methodology L167 | Textual Risk Disclosures and Investors' Risk Perceptions.pdf |
| [dyer2017](https://doi.org/10.1016/j.jacceco.2017.07.002) | uvod L26, 02_literature_review L70, 04_methodology L175 | The Evolution of 10K Textual Disclosure Evidence from Latent Dirichlet Allocation.pdf |
| [bao2014](https://doi.org/10.1287/mnsc.2014.1930) | 02_literature_review L42 | Online source |
| [cazier2021](https://doi.org/10.2308/tar-2018-0657) | 02_literature_review L81, 04_methodology L173 | Are lengthy and boilerplate risk factor disclosures inadequate.pdf |
| [loughran2011](https://doi.org/10.1111/j.1540-6261.2010.01625.x) | 02_literature_review L103, 03_data L237, 04_methodology L65, 04_methodology L151, 04_methodology L201 | When_is_a_Liability_not_a_Liability_Textual_Analysis_Dictionaries_and_10-Ks.pdf |
| [loughran2016](https://doi.org/10.1111/1475-679X.12123) | 02_literature_review L116 | Textual analysis in accounting and finance A survey.pdf |
| [hope2016](https://doi.org/10.1007/s11142-016-9371-1) | 02_literature_review L122, 04_methodology L176, 04_methodology L183 | The benefits of specific risk-factor disclosures.pdf |
| [hoberg2016](https://doi.org/10.1086/688176) | 02_literature_review L163, zaver L45 | Text-Based Network Industries.pdf |
| [brown2011](https://doi.org/10.1111/j.1475-679x.2010.00396.x) | 02_literature_review L171 | Year-over-Year MD&A Modifications.pdf |
| [fama1992](https://doi.org/10.1111/j.1540-6261.1992.tb04398.x) | 03_data L42 | The Cross-Section of Expected Stock Returns.pdf |
| [chychyla2015](https://doi.org/10.2308/isys-50922) | 03_data L112 | Using XBRL to Conduct a Large-Scale Study of Discrepancies between the Accounting Numbers in Compustat and SEC 10-K Filings.pdf |
| [sec_cyber2023](https://www.sec.gov/rule-release/33-11216) | 03_data L195 | Online source |
| [loughran_mcdonald_2025](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) | 03_data L239 | data/lm_master.csv |
| [sec_form10k_2014](https://www.sec.gov/files/2017-03/form10-k.pdf) | 03_data L272 | U.S. SEC (2014). Form 10-K [SEC Form 1673, revision 11:14.pdf |
| [kogan2009](https://doi.org/10.3115/1620754.1620794) | 04_methodology L65, 04_methodology L92 | Predicting Risk from Financial Reports with Regression.pdf |
| [kronmal1993](https://doi.org/10.2307/2983064) | 04_methodology L205 | Spurious correlation and the fallacy of the ratio standard revisited..pdf |
| [cameron2011robust](https://doi.org/10.1198/jbes.2010.07136) | 04_methodology L293 | Online source |
| [petersen2009](https://doi.org/10.1093/rfs/hhn053) | 04_methodology L293 | Estimating Standard Errors in Finance Panel Data Sets.pdf |
| [cameron2008](https://doi.org/10.1162/rest.90.3.414) | 04_methodology L299 | Bootstrap-Based Improvements for Inference with Clustered Errors.pdf |
| [delta_fy2019](https://www.sec.gov/Archives/edgar/data/27904/000002790420000004/dal-20191231.htm) | 05_results L47 | Online source |
| [delta_china](https://pro.delta.com/content/agency/us/en/news/news-archive/2020/january-2020/delta-to-temporarily-suspend-all-u-s--china-flying-.html) | 05_results L47 | Online source |
| [delta_march](https://pro.delta.com/content/agency/cn/zh/news/news-archive/2020/march-2020/delta-actions-to-address-financial-impact-of-covid-19.html) | 05_results L47 | Online source |
| [delta_fy2020](https://www.sec.gov/Archives/edgar/data/27904/000002790421000003/dal-20201231.htm) | 05_results L51 | Online source |
| [davis2020covid](https://doi.org/10.3386/w27867) | 05_results L51 | Online source |
| [webb2023](https://doi.org/10.1111/caje.12661) | inference L25 | Reworking wild bootstrap-based inference for clustered errors.pdf |
| holm1979 | app01 L88 | A Simple Sequentially Rejective Multiple Test Procedure.pdf |
| [slansky_replication](https://github.com/SimonSlansky/item1a-volatility-replication) | app03 L4 | Local replication directory |

Audited PDF SHA-256 · `c456094b602020a56558b5e2481a1a6a60b375c4d4160a11132ee68fd8bbea7b`
