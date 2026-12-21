-- Leakage guard: a product's popularity count can never exceed its number
-- of train interactions.
select p.parent_asin
from {{ ref('item_popularity_train') }} as p
left join (
    select parent_asin, count(*) as n
    from {{ ref('fct_interactions') }}
    where split = 'train'
    group by parent_asin
) as t using (parent_asin)
where t.n is null or p.n_train_interactions <> t.n
