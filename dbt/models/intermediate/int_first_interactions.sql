-- One interaction per (user, product): the earliest review. Reviews of
-- products without metadata are dropped (they can't be served).
select distinct on (r.user_id, r.parent_asin)
    r.user_id,
    r.parent_asin,
    r.rating,
    r.reviewed_at as interacted_at
from {{ ref('stg_reviews') }} as r
inner join {{ ref('stg_products') }} as p using (parent_asin)
order by r.user_id, r.parent_asin, r.reviewed_at
