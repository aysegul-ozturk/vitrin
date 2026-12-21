-- Fails (returns rows) if some user or product in the final interactions
-- is still below its k-core threshold.
select 'user' as kind, user_id as id, count(*) as n
from {{ ref('fct_interactions') }}
group by user_id
having count(*) < {{ var('kcore_user_min') }}

union all

select 'product', parent_asin, count(*)
from {{ ref('fct_interactions') }}
group by parent_asin
having count(*) < {{ var('kcore_item_min') }}
