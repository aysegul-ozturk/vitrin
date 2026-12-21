-- Full product catalog. Search covers every product, not only the ones
-- that survive k-core filtering, so this is built from staging.
select
    p.*,
    (p.title is not null)            as has_title,
    (p.image_url is not null)        as has_image,
    (p.description_text is not null) as has_description,
    (p.price is not null)            as has_price,
    exists (
        select 1 from {{ ref('fct_interactions') }} as f
        where f.parent_asin = p.parent_asin
    )                                as in_interactions
from {{ ref('stg_products') }} as p
