// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::SchedulerCliArgs;
use std::path::PathBuf;

#[derive(clap::Args, Debug, Clone)]
pub(crate) struct DiskArgs {
    /// Existing dedicated directory on the mounted drive. No implicit /tmp fallback.
    #[arg(long, requires = "l3_nvme_revision")]
    pub(crate) l3_nvme_dir: Option<PathBuf>,
    /// Immutable model/kernel revision; change when replacing artifacts or switching trust domains.
    #[arg(long, requires = "l3_nvme_dir")]
    pub(crate) l3_nvme_revision: Option<String>,
    /// Media policy: buffered group commit for SSD (default), immediate commit for Optane.
    #[arg(long, value_parser = ["ssd", "optane"], requires = "l3_nvme_dir")]
    pub(crate) l3_nvme_io_profile: Option<String>,
}
impl SchedulerCliArgs {
    pub(crate) fn prefix_disk(
        &self,
        hicache: Option<f32>,
    ) -> anyhow::Result<Option<onecat_plan::config::PrefixDiskConfig>> {
        let Some(path) = self.prefix_disk_args.l3_nvme_dir.as_ref() else {
            anyhow::ensure!(
                self.dp != 1 || self.l3_nvme_gb == 0.0,
                "normal TP disk caching requires --l3-nvme-dir and --l3-nvme-revision"
            );
            return Ok(None);
        };
        anyhow::ensure!(
            self.dp == 1 && self.ep == 1 && self.pd_role == "colocated",
            "disk prefix restore requires a single colocated TP group"
        );
        anyhow::ensure!(
            path.is_absolute()
                && self.l3_nvme_gb.is_finite()
                && self.l3_nvme_gb > 0.0
                && hicache.is_some_and(|x| x.is_finite() && x > 0.0),
            "disk prefix cache needs an absolute mount path, positive --l3-nvme-gb and positive --hicache-gb"
        );
        let revision = self
            .prefix_disk_args
            .l3_nvme_revision
            .as_deref()
            .unwrap_or_default()
            .trim();
        anyhow::ensure!(!revision.is_empty(), "empty prefix cache revision");
        Ok(Some(onecat_plan::config::PrefixDiskConfig {
            directory: path.clone(),
            revision: revision.to_string(),
            medium: match self.prefix_disk_args.l3_nvme_io_profile.as_deref() {
                None | Some("ssd") => onecat_plan::config::PrefixDiskMedium::Ssd,
                Some("optane") => onecat_plan::config::PrefixDiskMedium::Optane,
                _ => anyhow::bail!("unknown file prefix I/O profile"),
            },
        }))
    }
}
