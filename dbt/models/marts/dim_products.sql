-- Full product catalog. Search covers every product, not only the ones
-- that survive k-core filtering, so this is built from staging.
with products_in_interactions as (
    select distinct parent_asin from {{ ref('fct_interactions') }}
)

select
    p.*,
    (p.title is not null)            as has_title,
    (p.image_url is not null)        as has_image,
    (p.description_text is not null) as has_description,
    (p.price is not null)            as has_price,
    (i.parent_asin is not null)      as in_interactions
from {{ ref('stg_products') }} as p
left join products_in_interactions as i using (parent_asin)
