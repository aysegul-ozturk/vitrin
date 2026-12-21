{#
  Iterative k-core pruning on an existing table with user_id and
  parent_asin columns. Each pass deletes every row whose user has fewer
  than user_min rows or whose product has fewer than item_min rows, then
  repeats until a pass deletes nothing.

  Why DELETE in a loop and not one SELECT: each pass only needs two
  GROUP BYs (hash aggregates) over what is left, and the table shrinks as
  it goes. A single recursive query has to keep every intermediate pass,
  which on millions of rows means gigabytes of temporary data.
#}
{% macro kcore_prune(relation, user_min, item_min, max_passes=500) %}
    {% if execute %}
        {% set state = namespace(done=false, passes=0, deleted_total=0) %}
        {% for _ in range(max_passes) %}
            {% if not state.done %}
                {% set prune_sql %}
                    with low_users as (
                        select user_id from {{ relation }}
                        group by user_id having count(*) < {{ user_min }}
                    ),
                    low_items as (
                        select parent_asin from {{ relation }}
                        group by parent_asin having count(*) < {{ item_min }}
                    ),
                    deleted as (
                        delete from {{ relation }} as t
                        where t.user_id in (select user_id from low_users)
                           or t.parent_asin in (select parent_asin from low_items)
                        returning 1
                    )
                    select count(*) from deleted
                {% endset %}
                {% set n_deleted = run_query(prune_sql).columns[0].values()[0] %}
                {% set state.passes = state.passes + 1 %}
                {% set state.deleted_total = state.deleted_total + n_deleted %}
                {% if n_deleted == 0 %}{% set state.done = true %}{% endif %}
            {% endif %}
        {% endfor %}
        {% if not state.done %}
            {{ exceptions.raise_compiler_error("k-core pruning did not converge in " ~ max_passes ~ " passes") }}
        {% endif %}
        {{ log("k-core: " ~ state.passes ~ " passes, " ~ state.deleted_total ~ " rows removed from " ~ relation, info=true) }}
    {% endif %}
    select 1
{% endmacro %}

{# For tests: `dbt run-operation kcore_prune_table --args '{table: s.t, user_min: 2, item_min: 2}'` #}
{% macro kcore_prune_table(table, user_min, item_min) %}
    {% do run_query(kcore_prune(table, user_min, item_min)) %}
    {% do run_query("commit") %}
{% endmacro %}
