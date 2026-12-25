#!/bin/sh
# docker/build.sh -- build the radiance image from a commit with BuildKit (docker buildx) and tag it.
#
# The build context is `git archive` of the commit, so the image holds only committed files (no
# build trees, uncommitted edits or model files). With -s the archive is streamed over ssh to
# another machine's `docker buildx`, which builds and keeps the image; that machine needs only
# Docker with buildx.
#
#   docker/build.sh                       HEAD, here
#   docker/build.sh -s HOST               HEAD, built on and kept by HOST
#   docker/build.sh -r COMMIT             another commit
#   docker/build.sh -t 'gfx1200;gfx1201'  other GPU architectures (default
#                                         'gfx1201;gfx12-generic;gfx11-generic;gfx1150;gfx1151;gfx1152')
#   docker/build.sh -j 8                  compile jobs (default: one per core, capped at one per 3 GB
#                                         of the builder's available memory)
#   docker/build.sh -J 4                  fewer tests at a time (default: the compile jobs)
#   docker/build.sh -B 5                  multiply every test's CPU budget, for a host slower per
#                                         thread than the one the budgets were set on
#   docker/build.sh -E tokenizer_perf_test  leave tests matching a regex out of the test stage
#   docker/build.sh --target build        stop at a stage (tagged radiance-<stage>), e.g. for the
#                                         GPU test suites
#
# Tags: radiance:<project version>, radiance:<commit>, radiance:latest.
set -e
cd "$(dirname "$0")/.."

REV=HEAD
HOST=
TARGETS='gfx1201;gfx12-generic;gfx11-generic;gfx1150;gfx1151;gfx1152'
JOBS=
TEST_JOBS=
BUDGET_SCALE=
TEST_EXCLUDE=
STAGE=
while [ $# -gt 0 ]; do
    case "$1" in
        -s) shift; HOST="$1" ;;
        -r) shift; REV="$1" ;;
        -t) shift; TARGETS="$1" ;;
        -j) shift; JOBS="$1" ;;
        -J) shift; TEST_JOBS="$1" ;;
        -B) shift; BUDGET_SCALE="$1" ;;
        -E) shift; TEST_EXCLUDE="$1" ;;
        --target) shift; STAGE="$1" ;;
        *)  echo "docker/build.sh: unknown option $1" >&2; exit 2 ;;
    esac
    shift
done

shq() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

# Validate option values before passing them to ssh or docker buildx.
if [ -n "$HOST" ]; then
    case "$HOST" in
        -*|*[[:space:]]*) echo "docker/build.sh: invalid host '$HOST'" >&2; exit 2 ;;
    esac
fi
if [ -n "$STAGE" ]; then
    case "$STAGE" in
        *[!A-Za-z0-9_.-]*) echo "docker/build.sh: invalid target stage '$STAGE'" >&2; exit 2 ;;
    esac
fi
for _num in "$JOBS" "$TEST_JOBS"; do
    if [ -n "$_num" ]; then
        case "$_num" in
            *[!0-9]*) echo "docker/build.sh: job count must be a positive integer, got '$_num'" >&2; exit 2 ;;
        esac
    fi
done
if [ -n "$BUDGET_SCALE" ]; then
    case "$BUDGET_SCALE" in
        *[!0-9.]*) echo "docker/build.sh: budget scale must be numeric, got '$BUDGET_SCALE'" >&2; exit 2 ;;
    esac
fi

# A device-kernel translation unit takes 2-3 GB under hipcc, and the llvm stage's compiles are
# similar: one job per core runs a 32-thread host with 16 GB out of memory, and the kernel's OOM
# kill surfaces only as a failed step. Unless -j says otherwise, cap the jobs at one per 3 GB of
# the builder's MemAvailable (this host, or HOST's with -s).
if [ -z "$JOBS" ]; then
    PROBE='echo $(nproc) $(awk "/^MemAvailable:/ {print int(\$2 / 3145728)}" /proc/meminfo)'
    if [ -n "$HOST" ]; then set -- $(ssh -- "$HOST" "$PROBE"); else set -- $(sh -c "$PROBE"); fi
    CORES=${1:-1}; BYMEM=${2:-1}
    [ "$BYMEM" -ge 1 ] || BYMEM=1
    if [ "$BYMEM" -lt "$CORES" ]; then
        JOBS=$BYMEM
        echo "docker/build.sh: $JOBS compile jobs (3 GB each of the builder's available memory; -j to override)"
    fi
fi

SHA=$(git rev-parse --short=12 "$REV^{commit}")
VERSION=$(git show "$SHA:CMakeLists.txt" | sed -n 's/^project(radiance VERSION \([0-9.]*\).*/\1/p')
[ -n "$VERSION" ] || { echo "docker/build.sh: no project version in CMakeLists.txt" >&2; exit 1; }

echo "radiance $VERSION ($SHA) for $TARGETS${HOST:+ on $HOST}${STAGE:+, stage $STAGE}"
if [ -n "$HOST" ]; then
    REMOTE_CMD="docker buildx build --load"
    REMOTE_CMD="$REMOTE_CMD --build-arg $(shq "GPU_TARGETS=$TARGETS")"
    REMOTE_CMD="$REMOTE_CMD --build-arg $(shq "JOBS=$JOBS")"
    REMOTE_CMD="$REMOTE_CMD --build-arg $(shq "TEST_JOBS=$TEST_JOBS")"
    REMOTE_CMD="$REMOTE_CMD --build-arg $(shq "TEST_CPU_BUDGET_SCALE=$BUDGET_SCALE")"
    REMOTE_CMD="$REMOTE_CMD --build-arg $(shq "TEST_EXCLUDE=$TEST_EXCLUDE")"
    REMOTE_CMD="$REMOTE_CMD --build-arg $(shq "VERSION=$VERSION")"
    REMOTE_CMD="$REMOTE_CMD --build-arg $(shq "REVISION=$SHA")"
    if [ -n "$STAGE" ]; then
        REMOTE_CMD="$REMOTE_CMD -t $(shq "radiance-$STAGE") --target $(shq "$STAGE")"
    else
        REMOTE_CMD="$REMOTE_CMD -t $(shq "radiance:$VERSION") -t $(shq "radiance:$SHA") -t radiance:latest"
    fi
    REMOTE_CMD="$REMOTE_CMD -"
    git archive --format=tar "$SHA" | ssh -- "$HOST" "$REMOTE_CMD"
else
    set -- \
        --load \
        --build-arg "GPU_TARGETS=$TARGETS" \
        --build-arg "JOBS=$JOBS" \
        --build-arg "TEST_JOBS=$TEST_JOBS" \
        --build-arg "TEST_CPU_BUDGET_SCALE=$BUDGET_SCALE" \
        --build-arg "TEST_EXCLUDE=$TEST_EXCLUDE" \
        --build-arg "VERSION=$VERSION" \
        --build-arg "REVISION=$SHA"
    if [ -n "$STAGE" ]; then
        set -- "$@" -t "radiance-$STAGE" --target "$STAGE"
    else
        set -- "$@" -t "radiance:$VERSION" -t "radiance:$SHA" -t radiance:latest
    fi
    git archive --format=tar "$SHA" | docker buildx build "$@" -
fi
