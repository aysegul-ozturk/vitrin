# All_Beauty data notes

- 701,528 reviews, 112,590 products, 631,986 users; 2000–2023 (2023 is partial).
- Product key is parent_asin (joins with meta); asin is the variant.
- 7,276 duplicate reviews on (user_id, parent_asin, timestamp) → deduplicated in staging.
- Users are very sparse: only 7.7% have 2+ reviews → cold-start is the default case.
- 58% of products have 2+ reviews, 24% have 5+; long-tailed distribution.
- Meta: price 84%, description 83%, features 85% empty; title never empty → text representation relies on title, image representation matters more.
- Decision: 2-core on users, 5-core on products; time split around 2022.
- Open question: move to a larger category if user sparsity becomes a problem.