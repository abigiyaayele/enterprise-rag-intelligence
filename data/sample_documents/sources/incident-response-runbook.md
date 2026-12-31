# Incident Response Runbook

Document ID: IT-011
Department: IT
Version: 2.0
Status: Active
Effective date: 2025-06-10
Owner: IT Operations Lead

## When to use this runbook

Use this runbook when a system is down, when data may have been exposed, or when a device may be infected. For a power failure that affects stored medicines, use the Cold Chain Handling Procedure instead.

## Severity levels

The first responder sets the severity. It can be changed later as more becomes known.

| Severity | Definition | First response | Status updates |
| --- | --- | --- | --- |
| SEV1 | Orders or cold chain monitoring stopped, or Restricted data exposed | 15 minutes | Every 30 minutes |
| SEV2 | A major function is degraded and there is no workaround | 1 hour | Every 2 hours |
| SEV3 | Limited effect and a workaround exists | 4 working hours | Daily |

## Roles

The incident commander makes decisions and does not do hands-on repair work. The technical lead investigates and repairs. The communications lead writes updates for staff and customers. For a SEV1 incident these are always three different people.

## First steps for a suspected breach

1. Disconnect the affected device from the network, but leave it switched on so that evidence in memory is kept.
2. Call the service desk on extension 4400, which is staffed day and night.
3. Write down what you saw and when you saw it.
4. Do not delete files, run clean-up tools or contact the suspected attacker.

## Ransomware

Isolate the network segment and stop the nightly backup job so that good backups are not overwritten. Halcyon does not pay ransoms. Systems are restored from the most recent clean offline copy, starting with order processing, then cold chain monitoring, then finance.

## Order system outage

If the order system is down for more than 45 minutes, customer service switches to the paper order form. Orders from hospitals are taken first. Paper orders are entered into the system within 24 hours after it is restored.

The target recovery time for the order system is 4 hours, and the target recovery point is 1 hour of lost data. For the finance system the recovery time is 24 hours.

## Notifying other parties

The Information Security Officer decides whether a breach must be reported. When personal data is involved, the data protection authority is notified within 72 hours of discovery. Affected customers are told as soon as the facts are clear.

## After the incident

The incident commander holds a review within 5 working days for SEV1 and SEV2 incidents. The review looks for causes and does not blame individuals. Actions are given an owner and a due date and are checked monthly.
