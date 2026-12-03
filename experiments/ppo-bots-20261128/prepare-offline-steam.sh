#!/bin/bash
set -eu

# A resumed Boat can serve a temporary filesystem while it restores the VM disk.
# Wine identifies a prefix by device and inode. Starting Steam on the temporary
# mount would give it a different Wine session from later game processes.
until [ "$(findmnt -n -o FSTYPE -T "$HOME/.local/share/brawl-lab/wine")" = ext4 ]; do
    sleep 5
done

ns=brawl-local-matches
if ! sudo -n ip netns list | grep -Eq "^$ns([[:space:]]|$)"; then
    sudo -n ip netns add "$ns"
fi
sudo -n ip -n "$ns" link set lo up
test "$(sudo -n ip -n "$ns" -o link show | wc -l)" -eq 1
test -z "$(sudo -n ip -n "$ns" route show)"
test -z "$(sudo -n ip -n "$ns" -6 route show default)"
