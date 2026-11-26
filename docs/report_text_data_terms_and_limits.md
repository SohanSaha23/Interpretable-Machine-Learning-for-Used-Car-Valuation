# Text for the report: data source, terms of use and limitations

Paste these into the report (Data Collection and Limitations sections). They describe what was actually done.

## Data source and terms of use

The dataset was collected from publicly visible used-car listing pages on CarDekho in 2026 (exact dates are in the scrape_date column). The crawler respected robots.txt, never requested disallowed paths, waited 2–4 seconds between requests and identified itself honestly as an academic project. CarDekho's Terms of Use were reviewed after collection. They prohibit copying content or gathering data through automated means without permission, and permit use for personal, non-commercial purposes only. We therefore stopped all further collection, use the data solely for this non-commercial academic project, and do not publish or redistribute the raw pages or the dataset. Seller location fields (coordinates and locality) are removed from anything shared, and no names or phone numbers were ever extracted. The project guide, Dinesh Kumar, has been informed. [Keep this sentence only once you have told him.]

## Data quality checks (manual)

- **Extraction accuracy:** 30 random listings were re-checked by hand against the live page. Kilometres, year, fuel, transmission, owner count and variant matched in 30/30. Price matched in 26/30; the 4 differences were genuine price changes made by the seller after collection (3 reductions, 1 increase), not extraction errors.
- **Listing turnover:** about 80–88% of re-checked listings had sold within roughly two months of collection (23 of 30 in the spot-check, 105 of 120 in the labelling sample).

## Limitations

- **Red-flag labels:** because most sampled listings had sold before they could be reviewed, only 13 of 120 could be judged by a person, which is too few to estimate precision. Of those 13, none of the 6 flagged listings showed a visible problem, while 2 of the 7 unflagged ones had a data error (a model year contradicting the registration card, and an inconsistent variant name), a kind of error the detector does not target. Flagged and unflagged listings also sold at almost the same rate (90% vs 88% of pages still online; Fisher exact p = 1.0), so selling speed gives no evidence either way. The red-flag detector is therefore evaluated mainly by controlled injection tests (simulated price cuts and odometer rollbacks); real-world precision remains unmeasured and is left for future work.
- **Service costs:** official service-cost schedules were available for 15 of the 40 most common models (21 model–fuel entries, covering about a third of listings). Costs for the other models are estimated by a regression on engine size, fuel type and luxury brand, and are marked as estimates in the output.
- **Single source, single period:** all data comes from one platform over about one month, so results may not carry over to other platforms or later market conditions.
