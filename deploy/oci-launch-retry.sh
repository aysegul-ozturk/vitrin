#!/usr/bin/env bash
# Keep trying to create the Always Free Ampere VM until Oracle has capacity.
#
# Needs a configured OCI CLI (`oci setup config`) and a public subnet in the
# tenancy (created by the console wizard or "Start VCN Wizard").
#
#   caffeinate -i deploy/oci-launch-retry.sh
#
# Settings (environment):
#   SSH_KEY   public key for the ubuntu user   (default ~/.ssh/oracle_vitrin.pub)
#   SHAPES    "ocpus:memory" sizes, tried in order every round (default "2:12 1:6")
#             Never above 2:12, the Always Free limit.
#   INTERVAL  seconds between rounds           (default 90)
#   NAME      instance display name            (default vitrin)
set -euo pipefail

SSH_KEY="${SSH_KEY:-$HOME/.ssh/oracle_vitrin.pub}"
SHAPES="${SHAPES:-2:12 1:6}"
INTERVAL="${INTERVAL:-90}"
NAME="${NAME:-vitrin}"
SHAPE=VM.Standard.A1.Flex
CONFIG="${OCI_CLI_CONFIG_FILE:-$HOME/.oci/config}"

log() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
die() { log "ERROR: $*"; exit 1; }
notify() { command -v osascript >/dev/null && osascript -e "display notification \"$1\" with title \"Oracle\"" || true; }

command -v oci >/dev/null || die "oci CLI not found (brew install oci-cli)"
[[ -f "$CONFIG" ]] || die "$CONFIG missing; run: oci setup config"
[[ -f "$SSH_KEY" ]] || die "SSH key $SSH_KEY missing"

for size in $SHAPES; do
  ocpus=${size%:*}; mem=${size#*:}
  (( ocpus <= 2 && mem <= 12 )) || die "$size is above the Always Free limit (2:12)"
done

TENANCY=$(awk -F= '/^tenancy[[:space:]]*=/{gsub(/[[:space:]]/,"",$2); print $2; exit}' "$CONFIG")
[[ -n "$TENANCY" ]] || die "no tenancy in $CONFIG"

existing=$(oci compute instance list --compartment-id "$TENANCY" --display-name "$NAME" \
  --query 'data[?"lifecycle-state"!=`TERMINATED`].id | [0]' --raw-output 2>/dev/null || true)
[[ -z "$existing" || "$existing" == "null" ]] || die "an instance named $NAME already exists: $existing"

ADS=$(oci iam availability-domain list --compartment-id "$TENANCY" \
  --query "join(' ', data[*].name)" --raw-output)
IMAGE=$(oci compute image list --compartment-id "$TENANCY" \
  --operating-system "Canonical Ubuntu" --operating-system-version "24.04" \
  --shape "$SHAPE" --sort-by TIMECREATED --sort-order DESC --limit 1 \
  --query 'data[0].id' --raw-output 2>/dev/null)
SUBNET="${SUBNET_ID:-$(oci network subnet list --compartment-id "$TENANCY" \
  --query 'data[?"prohibit-public-ip-on-vnic"==`false`].id | [0]' --raw-output)}"

[[ -n "$IMAGE" && "$IMAGE" != "null" ]] || die "Ubuntu 24.04 ARM image not found"
[[ -n "$SUBNET" && "$SUBNET" != "null" ]] || die "no public subnet; create one with Networking > Virtual cloud networks > Start VCN Wizard"

log "availability domains: $ADS"
log "image: $IMAGE"
log "subnet: $SUBNET"
log "sizes: $SHAPES, every ${INTERVAL}s. Ctrl+C to stop."

round=0
while true; do
  round=$((round + 1))
  for size in $SHAPES; do
    ocpus=${size%:*}; mem=${size#*:}
    for ad in $ADS; do
      if out=$(oci compute instance launch \
            --compartment-id "$TENANCY" --availability-domain "$ad" \
            --display-name "$NAME" --shape "$SHAPE" \
            --shape-config "{\"ocpus\": $ocpus, \"memoryInGBs\": $mem}" \
            --image-id "$IMAGE" --subnet-id "$SUBNET" --assign-public-ip true \
            --boot-volume-size-in-gbs 100 \
            --ssh-authorized-keys-file "$SSH_KEY" \
            --query 'data.id' --raw-output 2>&1); then
        log "created $NAME ($ocpus OCPU, $mem GB) in $ad"
        log "instance: $out"
        log "public IP appears in the console under Compute > Instances in a minute or two"
        notify "vitrin created ($ocpus OCPU, $mem GB)"
        exit 0
      fi
      if grep -qiE 'capacity|TooManyRequests' <<<"$out"; then
        log "round $round: no capacity for $size in AD-${ad##*-AD-}"
      else
        log "unexpected error, stopping:"
        printf '%s\n' "$out"
        exit 1
      fi
      sleep 5
    done
  done
  sleep "$INTERVAL"
done
