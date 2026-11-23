# Citations check

Checked 2026-11-22 against the primary pages listed under each entry (arXiv abstract pages, Zenodo API records, PMLR, GitHub, Hugging Face, the EU legal notice PDF). Nothing was sent to these services except public URLs and search terms. "Not verified" marks what could not be confirmed from a primary source.

## Summary

| # | reference | repo status | action |
|---|---|---|---|
| 1 | ben-ge / BEN-GE-8K (Mommert et al., IGARSS 2023) | correct as far as it goes (no title or DOI) | add full reference; licence is CC-BY-4.0 (Zenodo), code GPL-3.0 |
| 2 | reBEN (Clasen et al.) | year is wrong: repo says 2024, venue is IGARSS 2025 | correct to "Clasen et al., 2025 (arXiv 2024)" |
| 3 | BigEarthNet v1 (Sumbul et al., IGARSS 2019) | correct | add full reference and DOI |
| 4 | CROMA (Fuller, Millard, Green, NeurIPS 2023) | correct | add arXiv id |
| 5 | Integrated Gradients (Sundararajan et al., ICML 2017) | year correct; venue missing | add title, ICML, PMLR 70:3319-3328 |
| 6 | RISE (Petsiuk et al., BMVC 2018) | correct | add title and venue |
| 7 | Grad x Input (Shrikumar et al.) | cited with no reference | cite Shrikumar et al., ICML 2017 (DeepLIFT) |
| 8 | CORINE Land Cover | no reference | add CLC 2018 product DOI |
| 9 | Copernicus Sentinel terms | stated only as "Copernicus products" | add legal notice and attribution wording |
| 10 | FAISS (Johnson et al.) | tool mentioned, not cited | add reference |
| 11 | InfoNCE (van den Oord et al., 2018) | loss named, not cited | add reference |

## Verified references

### 1. ben-ge and ben-ge-8k

- Verified: Michael Mommert, Nicolas Kesseli, Joelle Hanna, Linus Scheibenreif, Damian Borth, Begum Demir. "ben-ge: Extending BigEarthNet with Geographical and Environmental Data." IEEE International Geoscience and Remote Sensing Symposium (IGARSS), Pasadena, USA, 2023. arXiv:2307.01741, doi:10.48550/arXiv.2307.01741.
- Dataset record (ben-ge-8k): "ben-ge-8k: BigEarthNet Extended with Geographical and Environmental Data", Zenodo, doi:10.5281/zenodo.8121208, 8,000 patches, licence **cc-by-4.0** (Zenodo API field). The companion ESA WorldCover record doi:10.5281/zenodo.8129666 is also cc-by-4.0.
- Code licence: HSG-AIML/ben-ge repository is **GPL-3.0**. The repository states no separate data licence; it says the external sources are "freely accessible and public". The Sentinel and BigEarthNet components keep their own terms (items 3, 9).
- Sources: https://arxiv.org/abs/2307.01741, https://zenodo.org/api/records/8121208, https://zenodo.org/api/records/8129666, https://github.com/HSG-AIML/ben-ge
- Not verified: the IEEE Xplore DOI and page numbers of the IGARSS proceedings version (not found; do not invent one, cite the arXiv DOI).
- Repo currently says: footer and `docs/PROJECT_REPORT.md` section 10: "Mommert et al., IGARSS 2023"; `README.md` line 216 says the reference and licence still have to be verified.
- Corrected text: "BEN-GE-8K: M. Mommert, N. Kesseli, J. Hanna, L. Scheibenreif, D. Borth, B. Demir, 'ben-ge: Extending BigEarthNet with Geographical and Environmental Data,' IEEE IGARSS, Pasadena, 2023, arXiv:2307.01741. Data: Zenodo doi:10.5281/zenodo.8121208, licence CC-BY-4.0."
- Footer: the existing string "BEN-GE (Mommert et al., IGARSS 2023)" is correct, so `Footer.tsx` was not changed.

### 2. reBEN / BigEarthNet v2.0

- Verified: Kai Norman Clasen, Leonard Hackel, Tom Burgert, Gencer Sumbul, Begum Demir, Volker Markl. "reBEN: Refined BigEarthNet Dataset for Remote Sensing Image Analysis." arXiv:2407.03653 (first submitted 4 Jul 2024, v5 16 May 2025), doi:10.48550/arXiv.2407.03653. arXiv comment: "Accepted at IEEE International Geoscience and Remote Sensing Symposium (IGARSS) 2025." The Zenodo record also lists it as IGARSS 2025.
- Dataset: "BigEarthNet v2", Zenodo version 2.0.0, doi:10.5281/zenodo.10891137 (concept doi 10.5281/zenodo.10891136), published 2024-07-04, licence **cdla-permissive-1.0** (Zenodo API field). This confirms the repo's licence statement.
- Sources: https://arxiv.org/abs/2407.03653, https://zenodo.org/api/records/10891137
- Not verified: IEEE Xplore DOI and pages for IGARSS 2025.
- Repo currently says: "Clasen et al., 2024" (`README.md` 218, `PROJECT_REPORT.md` 502), with "verify before submission".
- Corrected text: "Cite the reBEN paper: K. N. Clasen, L. Hackel, T. Burgert, G. Sumbul, B. Demir, V. Markl, 'reBEN: Refined BigEarthNet Dataset for Remote Sensing Image Analysis,' IEEE IGARSS 2025 (arXiv:2407.03653, July 2024). Dataset: Zenodo doi:10.5281/zenodo.10891137, v2.0.0, CDLA-Permissive-1.0."

### 3. BigEarthNet v1

- Verified: Gencer Sumbul, Marcela Charfuelan, Begum Demir, Volker Markl. "BigEarthNet: A Large-Scale Benchmark Archive for Remote Sensing Image Understanding." IEEE IGARSS, Yokohama, Japan, 2019. arXiv:1902.06148; doi:10.1109/IGARSS.2019.8900532 (the DOI is taken from the reBEN Zenodo record's related identifiers).
- Sentinel-1 extension, which BEN-GE-8K S1 patches come from: Sumbul et al., "BigEarthNet-MM: A Large-Scale, Multimodal, Multilabel Benchmark Archive for Remote Sensing Image Classification and Retrieval," IEEE Geoscience and Remote Sensing Magazine, 2021, doi:10.1109/MGRS.2021.3089174 (DOI from the ben-ge GitHub citation list and the reBEN Zenodo record; the exact title wording was not checked on the publisher page, so verify before print).
- Sources: https://zenodo.org/api/records/10891137, https://github.com/HSG-AIML/ben-ge, https://arxiv.org/abs/1902.06148 (search result)
- Not verified: page range; the BigEarthNet v1 data licence (CDLA-Permissive-1.0 is stated by the reBEN record for v2 only).
- Repo currently says: "Sumbul et al., 2019". Correct.
- Corrected text: "G. Sumbul, M. Charfuelan, B. Demir, V. Markl, 'BigEarthNet: A Large-Scale Benchmark Archive for Remote Sensing Image Understanding,' IEEE IGARSS 2019, doi:10.1109/IGARSS.2019.8900532."

### 4. CROMA

- Verified: Anthony Fuller, Koreen Millard, James R. Green. "CROMA: Remote Sensing Representations with Contrastive Radar-Optical Masked Autoencoders." NeurIPS 2023 (37th Conference on Neural Information Processing Systems). arXiv:2311.00566.
- Licence: GitHub antofuller/CROMA is **MIT**; raw LICENSE reads "Copyright (c) 2023 Anthony Fuller", identical to `backend/app/models/CROMA_LICENSE`. Hugging Face antofuller/CROMA model card metadata also says MIT (model card README is empty).
- Sources: https://arxiv.org/abs/2311.00566, https://github.com/antofuller/CROMA, https://raw.githubusercontent.com/antofuller/CROMA/main/LICENSE, https://huggingface.co/antofuller/CROMA
- Not verified: the NeurIPS proceedings page number or OpenReview URL.
- Repo currently says: "Fuller, Millard, Green, NeurIPS 2023", MIT, copyright 2023 Anthony Fuller. All correct.
- Corrected text (addition only): "... NeurIPS 2023, arXiv:2311.00566."

### 5. Integrated Gradients

- Verified: Mukund Sundararajan, Ankur Taly, Qiqi Yan. "Axiomatic Attribution for Deep Networks." Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70:3319-3328, 2017. arXiv:1703.01365.
- Sources: https://proceedings.mlr.press/v70/sundararajan17a.html, https://arxiv.org/abs/1703.01365
- Repo currently says: "Sundararajan et al., 2017". Correct but incomplete.
- Corrected text: "Integrated Gradients (Sundararajan, Taly, Yan, 'Axiomatic Attribution for Deep Networks,' ICML 2017, PMLR 70:3319-3328)".

### 6. RISE deletion and insertion

- Verified: Vitali Petsiuk, Abir Das, Kate Saenko. "RISE: Randomized Input Sampling for Explanation of Black-box Models." British Machine Vision Conference (BMVC) 2018, Newcastle. arXiv:1806.07421. The deletion and insertion metrics are introduced in this paper.
- Sources: https://arxiv.org/abs/1806.07421; BMVC venue confirmed through a search result (researchr/author page). The official bmvc2018.org PDF could not be fetched (expired certificate).
- Not verified on the official proceedings page: page number (researchr gives page 151, treat as unconfirmed).
- Repo currently says: "Petsiuk et al., RISE, 2018". Correct.
- Corrected text: "deletion/insertion faithfulness metrics (Petsiuk, Das, Saenko, 'RISE: Randomized Input Sampling for Explanation of Black-box Models,' BMVC 2018)". Note that this project uses the deletion/insertion metric only, not the RISE saliency method.

### 7. Grad x Input

- Verified: Grad x Input is introduced in Shrikumar, Greenside, Shcherbina, Kundaje, "Not Just a Black Box: Learning Important Features Through Propagating Activation Differences," arXiv:1605.01713 (2016), and the ICML version Shrikumar, Greenside, Kundaje, "Learning Important Features Through Propagating Activation Differences," ICML 2017, PMLR 70:3145-3153, arXiv:1704.02685. Both are real and the pages were checked. That the gradient-times-input method is described in those papers (as a baseline attribution) is standard knowledge but I did not re-read the full texts.
- Sources: https://arxiv.org/abs/1704.02685, https://arxiv.org/abs/1605.01713
- Repo currently says: "Grad x Input" with no reference (the task text also guessed "Shrikumar et al.?").
- Corrected text: "Grad x Input (Shrikumar, Greenside, Kundaje, 'Learning Important Features Through Propagating Activation Differences,' ICML 2017, PMLR 70:3145-3153)".

### 8. CORINE Land Cover

- Verified: CORINE Land Cover 2018 is a Copernicus Land Monitoring Service product. Product DOIs: vector doi:10.2909/71c95a07-e296-44fc-b22b-415f42acfdf0, raster 100 m doi:10.2909/960998c1-1870-4e82-8051-6485205ebbac. reBEN's labels come from CLC 2018 (arXiv abstract). The vector DOI also appears in the reBEN Zenodo record as "isDerivedFrom".
- Source: https://land.copernicus.eu/en/products/corine-land-cover/clc2018
- Not verified: the licence wording and the preferred citation string (the page defers to the CLMS data policy, which was not fetched). BigEarthNet v1 labels come from CLC 2018 as well per the reBEN record; the repo uses the BEN-GE labels, so say "BigEarthNet labels derived from CORINE Land Cover" rather than claiming a specific CLC vintage for BEN-GE (not checked here).
- Repo currently says: "CORINE" without a reference (`SPEC.md` 37, `PROJECT_REPORT.md` 473).
- Corrected text: "CORINE Land Cover, Copernicus Land Monitoring Service, European Environment Agency, doi:10.2909/71c95a07-e296-44fc-b22b-415f42acfdf0 (vector, CLC 2018)."

### 9. Copernicus Sentinel data terms

- Verified (read the PDF): EU "Legal notice on the use of Copernicus Sentinel Data and Service Information": free, full and open access, no warranty; reproduction, distribution, public communication and adaptation allowed. When distributing or communicating to the public, give the notice "Copernicus Sentinel data [Year]"; for adapted or modified data "Contains modified Copernicus Sentinel data [Year]". Legal basis: Regulation (EU) No 377/2014 and Delegated Regulation (EU) No 1159/2013 (Art. 8 for attribution).
- Source: https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice
- Repo currently says: "Sentinel-1 and Sentinel-2 data are Copernicus products" (`PROJECT_REPORT.md` 504, `README.md` 220). The footer does not carry the attribution notice.
- Corrected text for section 10: "Contains modified Copernicus Sentinel data [year of acquisition; BigEarthNet patches are 2017-2018 acquisitions, check before stating]. Terms: EU legal notice on the use of Copernicus Sentinel Data and Service Information (free, full and open access; attribution required)." Suggested footer addition (not applied): "Contains modified Copernicus Sentinel data." The acquisition year is not verified here, hence the placeholder.

### 10. FAISS

- Verified: Jeff Johnson, Matthijs Douze, Herve Jegou. "Billion-scale similarity search with GPUs." arXiv:1702.08734 (2017), doi:10.48550/arXiv.1702.08734. The arXiv page lists no journal reference. It was later published in IEEE Transactions on Big Data (2019, vol. 7, no. 3, pp. 535-547); that venue was NOT verified in this check, so use the arXiv citation unless you confirm it. The FAISS maintainers also ask for Douze et al., "The Faiss library," arXiv:2401.08281 (2024); that id is from memory and was not fetched, mark as unverified.
- Source: https://arxiv.org/abs/1702.08734
- Repo currently says: faiss mentioned as a backend only (`SPEC.md` 272, `PROJECT_REPORT.md` 361).
- Corrected text: "FAISS: J. Johnson, M. Douze, H. Jegou, 'Billion-scale similarity search with GPUs,' arXiv:1702.08734, 2017."

### 11. InfoNCE

- Verified: Aaron van den Oord, Yazhe Li, Oriol Vinyals. "Representation Learning with Contrastive Predictive Coding." arXiv:1807.03748 (2018, v2 Jan 2019). It is an arXiv preprint (no venue listed on the abstract page). InfoNCE is the loss introduced in this paper.
- Source: https://arxiv.org/abs/1807.03748
- Repo currently says: "InfoNCE" without a reference (`README.md` 13, `SPEC.md` 299, `PROJECT_REPORT.md` 140). Note the repo uses the symmetric, CLIP-style form with a learnable temperature; if you want to cite that variant, also cite Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML 2021 (not fetched, from memory, unverified).
- Corrected text: "symmetric InfoNCE loss (van den Oord, Li, Vinyals, 'Representation Learning with Contrastive Predictive Coding,' arXiv:1807.03748, 2018)".

## Suggested replacement for `docs/PROJECT_REPORT.md` section 10 (for the orchestrator to apply)

- BEN-GE-8K: Mommert et al., "ben-ge: Extending BigEarthNet with Geographical and Environmental Data," IEEE IGARSS 2023, arXiv:2307.01741; data Zenodo doi:10.5281/zenodo.8121208, CC-BY-4.0 (code GPL-3.0).
- reBEN: Clasen et al., "reBEN: Refined BigEarthNet Dataset for Remote Sensing Image Analysis," IGARSS 2025 (arXiv:2407.03653); dataset Zenodo doi:10.5281/zenodo.10891137, CDLA-Permissive-1.0. BigEarthNet: Sumbul et al., IGARSS 2019, doi:10.1109/IGARSS.2019.8900532.
- CROMA: Fuller, Millard, Green, NeurIPS 2023, arXiv:2311.00566; MIT, copyright 2023 Anthony Fuller.
- Explanations: Integrated Gradients (Sundararajan et al., ICML 2017); Grad x Input (Shrikumar et al., ICML 2017); deletion/insertion metric (Petsiuk et al., BMVC 2018).
- Tools: FAISS (Johnson et al., arXiv:1702.08734); InfoNCE (van den Oord et al., arXiv:1807.03748).
- Data terms: CORINE Land Cover (CLMS, doi:10.2909/71c95a07-e296-44fc-b22b-415f42acfdf0); "Contains modified Copernicus Sentinel data" per the EU legal notice.

## Other inconsistency spotted (not a citation)

`README.md` line 105 says Grad x Input is the console default, while `SPEC.md` line 381 says the default is IG. `ExplainPanel.tsx` also labels Grad x Input as default. SPEC is the odd one out.
