-- Row counts through the pipeline, one row per metric. Use it to pick the
-- split boundaries and to see what each filtering step removes.
with raw_reviews as (select count(*) as n from {{ source('raw', 'reviews') }}),
     stg_reviews as (select count(*) as n from {{ ref('stg_reviews') }}),
     pairs as (select count(distinct (user_id, parent_asin)) as n from {{ ref('stg_reviews') }}),
     orphan_reviews as (
         select count(*) as n from {{ ref('stg_reviews') }} as r
         where not exists (select 1 from {{ ref('stg_products') }} as p where p.parent_asin = r.parent_asin)
     ),
     fct as (select * from {{ ref('fct_interactions') }}),
     products as (select * from {{ ref('dim_products') }})

select 'raw_reviews' as metric, n::numeric as value from raw_reviews
union all select 'stg_reviews', n from stg_reviews
union all select 'distinct_user_product_pairs', n from pairs
union all select 'reviews_without_product_metadata', n from orphan_reviews
union all select 'kcore_interactions', count(*) from fct
union all select 'kcore_users', count(distinct user_id) from fct
union all select 'kcore_products', count(distinct parent_asin) from fct
union all select 'interactions_' || split, count(*) from fct group by split
union all select 'test_users_without_train_history',
                 count(distinct user_id) from fct where split = 'test' and not user_has_train_history
union all select 'products_total', count(*) from products
union all select 'pct_products_with_image', round(100.0 * avg(has_image::int), 1) from products
union all select 'pct_products_with_price', round(100.0 * avg(has_price::int), 1) from products
union all select 'pct_products_with_description', round(100.0 * avg(has_description::int), 1) from products
