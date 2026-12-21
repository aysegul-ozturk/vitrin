-- Popularity baseline. Counted on the TRAIN split only: counting val/test
-- interactions here would leak the future into the baseline.
select
    parent_asin,
    count(*)                                     as n_train_interactions,
    avg(rating)::numeric(3, 2)                   as avg_train_rating,
    rank() over (order by count(*) desc)         as popularity_rank
from {{ ref('fct_interactions') }}
where split = 'train'
group by parent_asin
