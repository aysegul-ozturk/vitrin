-- Fails (returns rows) if k-core filtering did not converge: some user or
-- product is still below its threshold. Fix: raise var kcore_iterations.
select 'user' as kind, user_id as id, count(*) as n
from {{ ref('fct_interactions') }}
group by user_id
having count(*) < {{ var('kcore_user_min') }}

union all

select 'product', parent_asin, count(*)
from {{ ref('fct_interactions') }}
group by parent_asin
having count(*) < {{ var('kcore_item_min') }}
