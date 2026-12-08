// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

/**
 * @title  MedicalIoTAudit
 * @notice Immutable on-chain audit ledger for the DoberChain IDS.
 *
 * @dev    Architecture:
 *           - The IDS backend (owner) calls logIncident() for every
 *             mitigated flow. The alertId is a keccak256 hash of the
 *             flow UID, making it deterministic and collision-resistant.
 *           - SOC analysts call overrideDecision() from their own
 *             Ethereum accounts; msg.sender is stored for accountability.
 *           - All writes emit events, giving off-chain consumers
 *             (dashboards, SIEM tools) an indexed, filterable feed.
 *
 * Compliance target: IEC 62443-2-1 / HIPAA audit-trail requirements.
 */
contract MedicalIoTAudit {

    // =========================================================================
    // Data Structures
    // =========================================================================

    /**
     * @notice Full record of a single network security incident.
     *
     * @param flowHash         Keccak256 hex string of the Zeek flow UID
     *                         (e.g. "0xabcd..."). Links this on-chain record
     *                         back to the raw log file entry.
     * @param riskScore        ML risk score at time of detection [0-100].
     * @param mitigationApplied  Enforcement tier applied by the IDS:
     *                           "NONE" | "THROTTLED" | "BLOCKED".
     * @param timestamp        Block timestamp when the incident was logged
     *                         (seconds since Unix epoch, set by the EVM).
     * @param humanOverridden  True once an analyst has called overrideDecision().
     * @param overrideReason   Free-text justification provided by the analyst.
     * @param overrideAuthor   Ethereum address of the analyst who overrode.
     *                         Zero address (0x000...0) when not yet overridden.
     */
    struct SecurityEvent {
        string  flowHash;
        uint8   riskScore;
        string  mitigationApplied;
        uint256 timestamp;
        bool    humanOverridden;
        string  overrideReason;
        address overrideAuthor;
    }

    // =========================================================================
    // State Variables
    // =========================================================================

    /// @notice Address of the deploying IDS node. Only it may log new incidents.
    address public owner;

    /// @notice Total number of incidents logged (useful for off-chain polling).
    uint256 public totalIncidents;

    /**
     * @notice Core audit ledger.
     * @dev    Key:   bytes32 alertId  — keccak256(abi.encodePacked(flowUID))
     *                generated off-chain by the Python handler before calling
     *                logIncident(). Using bytes32 saves ~20% gas vs. string keys.
     *         Value: SecurityEvent struct
     */
    mapping(bytes32 => SecurityEvent) private incidents;

    // =========================================================================
    // Events
    // =========================================================================

    /**
     * @notice Emitted every time the IDS backend logs a new security incident.
     * @param alertId    Indexed — enables O(1) off-chain lookup by alert ID.
     * @param sourceFlow Human-readable flow UID for log correlation.
     * @param riskScore  Risk score at time of detection.
     * @param mitigation Enforcement action taken.
     * @param timestamp  EVM block.timestamp of the logging transaction.
     */
    event IncidentLogged(
        bytes32 indexed alertId,
        string          sourceFlow,
        uint8           riskScore,
        string          mitigation,
        uint256         timestamp
    );

    /**
     * @notice Emitted when a human analyst overrides an automated decision.
     * @param alertId   Indexed — correlates override with its parent incident.
     * @param analyst   Indexed — Ethereum address of the overriding analyst.
     * @param reason    Analyst's free-text justification.
     * @param timestamp EVM block.timestamp of the override transaction.
     */
    event HumanOverride(
        bytes32 indexed alertId,
        address indexed analyst,
        string          reason,
        uint256         timestamp
    );

    // =========================================================================
    // Modifiers
    // =========================================================================

    /**
     * @dev Restricts a function to the contract owner (the IDS deployer node).
     *      Reverts with a descriptive message rather than a bare revert()
     *      so that the Python caller receives a usable error string.
     */
    modifier onlyOwner() {
        require(
            msg.sender == owner,
            "MedicalIoTAudit: caller is not the authorised IDS node"
        );
        _;
    }

    // =========================================================================
    // Constructor
    // =========================================================================

    /**
     * @notice Sets the deploying address as the permanent owner / IDS node.
     * @dev    Ownership is intentionally NOT transferable. If the IDS node key
     *         is rotated, redeploy the contract and update contract_config.json.
     */
    constructor() {
        owner = msg.sender;
    }

    // =========================================================================
    // Write Functions
    // =========================================================================

    /**
     * @notice Log a new security incident on-chain.
     * @dev    Only callable by the contract owner (the IDS Python backend).
     *         Reverts if the alertId has already been logged — immutability
     *         is enforced at the contract level, not just by convention.
     *
     * @param _alertId     bytes32 key: keccak256(abi.encodePacked(flow_uid))
     *                     computed in Python with:
     *                     Web3.keccak(text=flow_uid)
     * @param _flowHash    Zeek flow UID string, e.g. "10.0.0.10:54321-..."
     * @param _riskScore   ML risk score [0–100]. Stored as uint8 (saves gas).
     * @param _mitigation  Enforcement tier: "NONE" | "THROTTLED" | "BLOCKED"
     */
    function logIncident(
        bytes32       _alertId,
        string memory _flowHash,
        uint8         _riskScore,
        string memory _mitigation
    )
        external
        onlyOwner
    {
        // Immutability guard: each alertId can only ever be written once.
        require(
            bytes(incidents[_alertId].flowHash).length == 0,
            "MedicalIoTAudit: incident already logged for this alertId"
        );

        // Input validation
        require(bytes(_flowHash).length > 0,    "MedicalIoTAudit: flowHash cannot be empty");
        require(bytes(_mitigation).length > 0,  "MedicalIoTAudit: mitigation cannot be empty");
        require(_riskScore <= 100,              "MedicalIoTAudit: riskScore must be 0-100");

        // Write the immutable record.
        // timestamp is sourced from the EVM — not passed by the caller —
        // to prevent the IDS node from backdating entries.
        incidents[_alertId] = SecurityEvent({
            flowHash:          _flowHash,
            riskScore:         _riskScore,
            mitigationApplied: _mitigation,
            timestamp:         block.timestamp,
            humanOverridden:   false,
            overrideReason:    "",
            overrideAuthor:    address(0)
        });

        totalIncidents++;

        emit IncidentLogged(
            _alertId,
            _flowHash,
            _riskScore,
            _mitigation,
            block.timestamp
        );
    }

    /**
     * @notice Mark an automated decision as a false positive.
     * @dev    Callable by any externally owned account (any analyst).
     *         msg.sender is permanently recorded, creating an accountability
     *         trail. An incident can only be overridden once.
     *
     * @param _alertId  The bytes32 ID of the incident to override.
     * @param _reason   Mandatory free-text justification (e.g. "Firmware
     *                  update traffic from authorised device 10.0.0.10").
     */
    function overrideDecision(
        bytes32       _alertId,
        string memory _reason
    )
        external
    {
        require(
            bytes(incidents[_alertId].flowHash).length > 0,
            "MedicalIoTAudit: incident not found for this alertId"
        );
        require(
            !incidents[_alertId].humanOverridden,
            "MedicalIoTAudit: incident has already been overridden"
        );
        require(
            bytes(_reason).length > 0,
            "MedicalIoTAudit: override reason cannot be empty"
        );

        incidents[_alertId].humanOverridden = true;
        incidents[_alertId].overrideReason  = _reason;
        incidents[_alertId].overrideAuthor  = msg.sender;

        emit HumanOverride(
            _alertId,
            msg.sender,
            _reason,
            block.timestamp
        );
    }

    // =========================================================================
    // Read Functions
    // =========================================================================

    /**
     * @notice Retrieve the full SecurityEvent struct for a given alert.
     * @dev    Returns the struct as a tuple. In Python/web3.py this comes back
     *         as an AttributeDict with named fields matching the struct.
     *         Reverts if the alertId has never been logged — callers should
     *         use incidentExists() first if unsure.
     *
     * @param  _alertId  The bytes32 alert ID to query.
     * @return           The complete SecurityEvent struct.
     */
    function getEvent(bytes32 _alertId)
        external
        view
        returns (SecurityEvent memory)
    {
        require(
            bytes(incidents[_alertId].flowHash).length > 0,
            "MedicalIoTAudit: incident not found for this alertId"
        );
        return incidents[_alertId];
    }

    /**
     * @notice Check whether an alertId has been logged without reverting.
     * @dev    Use this before calling getEvent() if you are not certain
     *         the alertId exists (e.g. in a polling loop).
     *
     * @param  _alertId  The bytes32 alert ID to check.
     * @return           True if the incident exists, false otherwise.
     */
    function incidentExists(bytes32 _alertId)
        external
        view
        returns (bool)
    {
        return bytes(incidents[_alertId].flowHash).length > 0;
    }
}
