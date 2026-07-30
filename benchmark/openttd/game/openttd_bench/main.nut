/*
 * OpenTTD-Bench GameScript bridge.
 *
 * Protocol, admin <-> GameScript:
 *
 *   admin -> GS   Chunked JSON, because OpenTTD caps one admin->GS payload at
 *                 1450 bytes. Each chunk is {"t":"chunk","i":<index>,"n":<total>,
 *                 "d":"<fragment>"}. The GS concatenates fragments in index order
 *                 and parses once the last one arrives.
 *
 *   GS -> admin   GSAdmin.Send() is capped at 1450 bytes of resulting JSON, so
 *                 outgoing state is also chunked: {"t":"state","i":..,"n":..,
 *                 "d":".."}. The Python side reassembles.
 *
 * Commands the admin may send once reassembled:
 *
 *   {"cmd":"state"}                 dump the current observation
 *   {"cmd":"actions","batch":[..]}  execute actions in order, reply with results
 *   {"cmd":"advance","days":30}     let simulated time run, then reply "advanced"
 *   {"cmd":"ping"}                  reply "pong"
 *
 * Squirrel in OpenTTD has no JSON library, so encoding is written out by hand
 * below. It is verbose but has no dependencies and no surprises.
 */

const CHUNK_LIMIT = 1200;   // Leaves room for the envelope inside OpenTTD's 1450.
const MAX_OPS_PER_TICK = 6; // Bounded work per tick so the server stays responsive.

class OpenTTDBenchBridge extends GSController {
    company_id = 0;
    log_level = 1;
    inbox = null;          // Partial chunk assembly: index -> fragment
    inbox_expected = 0;
    pending = null;        // Parsed commands awaiting execution
    advance_until = 0;     // Date to run to, for "advance"
    seq = 0;               // Reply sequence number

    constructor() {
        inbox = {};
        pending = [];
    }
}

function OpenTTDBenchBridge::Start() {
    company_id = GSController.GetSetting("company_id");
    log_level = GSController.GetSetting("log_level");
    Log(1, "bridge started for company " + company_id);

    Reply("{\"t\":\"ready\",\"company\":" + company_id + "}");

    while (true) {
        HandleEvents();
        ProcessPending();
        this.Sleep(1);
    }
}

function OpenTTDBenchBridge::Log(level, message) {
    if (log_level >= level) GSLog.Info("[bench] " + message);
}

/* ------------------------------------------------------------------ */
/* Transport                                                          */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::Reply(json_text) {
    /* Chunk outgoing payloads: GSAdmin.Send silently fails above 1450 bytes of
     * resulting JSON, which would look like a hang rather than an error. */
    local total = json_text.len();
    local chunks = (total + CHUNK_LIMIT - 1) / CHUNK_LIMIT;
    if (chunks < 1) chunks = 1;
    seq = seq + 1;

    for (local index = 0; index < chunks; index++) {
        local start = index * CHUNK_LIMIT;
        local length = total - start;
        if (length > CHUNK_LIMIT) length = CHUNK_LIMIT;
        local fragment = (length > 0) ? json_text.slice(start, start + length) : "";
        GSAdmin.Send({
            t = "chunk",
            seq = seq,
            i = index,
            n = chunks,
            d = fragment
        });
    }
}

function OpenTTDBenchBridge::HandleEvents() {
    while (GSEventController.IsEventWaiting()) {
        local event = GSEventController.GetNextEvent();
        if (event == null) continue;
        if (event.GetEventType() != GSEvent.ET_ADMIN_PORT) continue;

        local payload = GSEventAdminPort.Convert(event);
        if (payload == null) continue;
        AcceptChunk(payload);
    }
}

function OpenTTDBenchBridge::AcceptChunk(payload) {
    /* The admin side always chunks, even for a one-chunk message, so there is a
     * single code path here rather than two that can disagree. */
    if (!("t" in payload) || payload.t != "chunk") {
        Log(1, "ignoring payload without a chunk envelope");
        return;
    }
    local index = payload.i;
    local total = payload.n;
    inbox_expected = total;
    inbox[index] <- payload.d;

    if (inbox.len() < inbox_expected) return;

    local assembled = "";
    for (local i = 0; i < inbox_expected; i++) {
        if (!(i in inbox)) {
            Log(1, "chunk " + i + " missing; discarding partial command");
            inbox = {};
            inbox_expected = 0;
            return;
        }
        assembled = assembled + inbox[i];
    }
    inbox = {};
    inbox_expected = 0;

    local command = ParseCommand(assembled);
    if (command != null) pending.push(command);
}

/* ------------------------------------------------------------------ */
/* Command dispatch                                                   */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::ProcessPending() {
    if (advance_until > 0) {
        if (GSDate.GetCurrentDate() >= advance_until) {
            advance_until = 0;
            Reply("{\"t\":\"advanced\",\"date\":" + GSDate.GetCurrentDate() + "}");
        }
        return;  /* Never interleave actions with time advancing. */
    }

    local budget = MAX_OPS_PER_TICK;
    while (pending.len() > 0 && budget > 0) {
        local command = pending.remove(0);
        Dispatch(command);
        budget = budget - 1;
    }
}

function OpenTTDBenchBridge::Dispatch(command) {
    local verb = ("cmd" in command) ? command.cmd : "";
    switch (verb) {
        case "ping":
            Reply("{\"t\":\"pong\"}");
            break;
        case "state":
            Reply(BuildState());
            break;
        case "advance":
            local days = ("days" in command) ? command.days : 30;
            advance_until = GSDate.GetCurrentDate() + days;
            Log(2, "advancing " + days + " days");
            break;
        case "actions":
            Reply(ExecuteBatch(("batch" in command) ? command.batch : []));
            break;
        default:
            Reply("{\"t\":\"error\",\"message\":\"unknown command\"}");
    }
}

/* ------------------------------------------------------------------ */
/* State extraction                                                   */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::BuildState() {
    local company = GSCompany.ResolveCompanyID(company_id);
    if (company == GSCompany.COMPANY_INVALID) {
        return "{\"t\":\"state\",\"error\":\"company does not exist\"}";
    }

    local date = GSDate.GetCurrentDate();
    local out = "{\"t\":\"state\"";
    out = out + ",\"date\":\"" + GSDate.GetYear(date) + "-" +
          Pad2(GSDate.GetMonth(date)) + "-" + Pad2(GSDate.GetDayOfMonth(date)) + "\"";
    out = out + ",\"cash\":" + GSCompany.GetBankBalance(company);
    out = out + ",\"loan\":" + GSCompany.GetLoanAmount();
    out = out + ",\"max_loan\":" + GSCompany.GetMaxLoanAmount();
    out = out + ",\"company_value\":" + GSCompany.GetQuarterlyCompanyValue(company, GSCompany.CURRENT_QUARTER);
    out = out + ",\"income\":" + GSCompany.GetQuarterlyIncome(company, GSCompany.CURRENT_QUARTER);
    out = out + ",\"expenses\":" + GSCompany.GetQuarterlyExpenses(company, GSCompany.CURRENT_QUARTER);
    out = out + ",\"map\":{\"width\":" + GSMap.GetMapSizeX() + ",\"height\":" + GSMap.GetMapSizeY() + "}";
    out = out + ",\"vehicles\":" + BuildVehicles(company);
    out = out + ",\"stations\":" + BuildStations(company);
    out = out + ",\"towns\":" + BuildTowns();
    out = out + ",\"industries\":" + BuildIndustries();
    out = out + "}";
    return out;
}

function OpenTTDBenchBridge::BuildVehicles(company) {
    local out = "[";
    local first = true;
    local list = GSVehicleList();
    for (local vehicle = list.Begin(); !list.IsEnd(); vehicle = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        out = out + "{\"vehicle_id\":" + vehicle;
        out = out + ",\"name\":\"" + Escape(GSVehicle.GetName(vehicle)) + "\"";
        out = out + ",\"kind\":" + GSVehicle.GetVehicleType(vehicle);
        out = out + ",\"age\":" + GSVehicle.GetAge(vehicle);
        out = out + ",\"reliability\":" + GSVehicle.GetReliability(vehicle);
        out = out + ",\"profit_this_year\":" + GSVehicle.GetProfitThisYear(vehicle);
        out = out + ",\"profit_last_year\":" + GSVehicle.GetProfitLastYear(vehicle);
        out = out + ",\"orders\":" + GSOrder.GetOrderCount(vehicle);
        out = out + ",\"in_depot\":" + (GSVehicle.IsInDepot(vehicle) ? "true" : "false");
        out = out + "}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildStations(company) {
    local out = "[";
    local first = true;
    local list = GSStationList(GSStation.STATION_ANY);
    for (local station = list.Begin(); !list.IsEnd(); station = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        local tile = GSStation.GetLocation(station);
        out = out + "{\"station_id\":" + station;
        out = out + ",\"name\":\"" + Escape(GSStation.GetName(station)) + "\"";
        out = out + ",\"tile\":[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
        out = out + "}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildTowns() {
    local out = "[";
    local first = true;
    local list = GSTownList();
    for (local town = list.Begin(); !list.IsEnd(); town = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        local tile = GSTown.GetLocation(town);
        out = out + "{\"town_id\":" + town;
        out = out + ",\"name\":\"" + Escape(GSTown.GetName(town)) + "\"";
        out = out + ",\"population\":" + GSTown.GetPopulation(town);
        out = out + ",\"tile\":[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
        out = out + "}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildIndustries() {
    local out = "[";
    local first = true;
    local list = GSIndustryList();
    for (local industry = list.Begin(); !list.IsEnd(); industry = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        local tile = GSIndustry.GetLocation(industry);
        out = out + "{\"industry_id\":" + industry;
        out = out + ",\"type\":" + GSIndustry.GetIndustryType(industry);
        out = out + ",\"name\":\"" + Escape(GSIndustry.GetName(industry)) + "\"";
        out = out + ",\"tile\":[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
        out = out + "}";
    }
    return out + "]";
}

/* ------------------------------------------------------------------ */
/* Action execution                                                   */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::ExecuteBatch(batch) {
    /* GSCompanyMode makes every construction call below act as the benchmark's
     * company rather than as the (company-less) game script. */
    local mode = GSCompanyMode(company_id);
    local out = "{\"t\":\"results\",\"results\":[";

    for (local index = 0; index < batch.len(); index++) {
        if (index > 0) out = out + ",";
        local action = batch[index];
        local verb = ("action" in action) ? action.action : "";
        local ok = false;
        local message = "";

        switch (verb) {
            case "BuildRoad":
                ok = GSRoad.BuildRoad(TileOf(action.from), TileOf(action.to));
                break;
            case "BuildRail":
                ok = GSRail.BuildRailTrack(TileOf(action.from), GSRail.RAILTRACK_NE_SW);
                break;
            case "TakeLoan":
                ok = GSCompany.SetLoanAmount(GSCompany.GetLoanAmount() + action.amount);
                break;
            case "RepayLoan":
                ok = GSCompany.SetLoanAmount(GSCompany.GetLoanAmount() - action.amount);
                break;
            case "RenameStation":
                ok = GSBaseStation.SetName(action.station_id, action.name);
                break;
            case "Demolish":
                ok = GSTile.DemolishTile(TileOf(action.from));
                break;
            case "SkipTurn":
                ok = true;
                break;
            default:
                /* Unimplemented verbs are reported honestly rather than silently
                 * treated as successes -- the Python side records the rejection. */
                message = "action not implemented by the bridge";
        }

        if (!ok && message == "") message = ErrorText();
        out = out + "{\"index\":" + index + ",\"ok\":" + (ok ? "true" : "false") +
              ",\"error\":\"" + Escape(message) + "\"}";
    }

    mode = null;  /* Leave company mode. */
    return out + "]}";
}

/* ------------------------------------------------------------------ */
/* Helpers                                                            */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::TileOf(pair) {
    return GSMap.GetTileIndex(pair[0], pair[1]);
}

function OpenTTDBenchBridge::ErrorText() {
    local error = GSError.GetLastError();
    if (error == GSError.ERR_NONE) return "";
    return GSError.GetLastErrorString();
}

function OpenTTDBenchBridge::Pad2(value) {
    return (value < 10) ? ("0" + value) : ("" + value);
}

function OpenTTDBenchBridge::Escape(text) {
    if (text == null) return "";
    local out = "";
    foreach (character in text) {
        if (character == '"') out = out + "\\\"";
        else if (character == '\\') out = out + "\\\\";
        else if (character == '\n') out = out + " ";
        else if (character < 32) out = out + " ";
        else out = out + character.tochar();
    }
    return out;
}

function OpenTTDBenchBridge::ParseCommand(text) {
    /* A deliberately minimal reader for the small command grammar above, since
     * Squirrel has no JSON library. It recognises the verb and the numeric and
     * array fields the bridge actually uses; anything else is reported back as an
     * error rather than guessed at. */
    local command = {};
    command.cmd <- ExtractString(text, "cmd");
    local days = ExtractNumber(text, "days");
    if (days != null) command.days <- days;
    if (text.find("\"batch\"") != null) command.batch <- ParseBatch(text);
    return command;
}

function OpenTTDBenchBridge::ExtractString(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return "";
    local colon = text.find(":", at + needle.len());
    if (colon == null) return "";
    local open = text.find("\"", colon);
    if (open == null) return "";
    local close = text.find("\"", open + 1);
    if (close == null) return "";
    return text.slice(open + 1, close);
}

function OpenTTDBenchBridge::ExtractNumber(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return null;
    local index = text.find(":", at + needle.len());
    if (index == null) return null;
    index = index + 1;
    local digits = "";
    while (index < text.len()) {
        local character = text[index];
        if (character == ' ') { index = index + 1; continue; }
        if ((character >= '0' && character <= '9') || character == '-') {
            digits = digits + character.tochar();
            index = index + 1;
            continue;
        }
        break;
    }
    if (digits == "") return null;
    return digits.tointeger();
}

function OpenTTDBenchBridge::ParseBatch(text) {
    /* The Python side sends one action per element with a flat shape, so the batch
     * is split on top-level braces inside the "batch" array. */
    local batch = [];
    local at = text.find("\"batch\"");
    if (at == null) return batch;
    local index = text.find("[", at);
    if (index == null) return batch;

    local depth = 0;
    local start = -1;
    while (index < text.len()) {
        local character = text[index];
        if (character == '{') {
            if (depth == 0) start = index;
            depth = depth + 1;
        } else if (character == '}') {
            depth = depth - 1;
            if (depth == 0 && start >= 0) {
                batch.push(ParseAction(text.slice(start, index + 1)));
                start = -1;
            }
        } else if (character == ']' && depth == 0) {
            break;
        }
        index = index + 1;
    }
    return batch;
}

function OpenTTDBenchBridge::ParseAction(text) {
    local action = {};
    action.action <- ExtractString(text, "action");
    local amount = ExtractNumber(text, "amount");
    if (amount != null) action.amount <- amount;
    local station = ExtractNumber(text, "station_id");
    if (station != null) action.station_id <- station;
    local name = ExtractString(text, "name");
    if (name != "") action.name <- name;
    local from_tile = ExtractPair(text, "from");
    if (from_tile != null) action.from <- from_tile;
    local to_tile = ExtractPair(text, "to");
    if (to_tile != null) action.to <- to_tile;
    local tile = ExtractPair(text, "tile");
    if (tile != null) action.tile <- tile;
    return action;
}

function OpenTTDBenchBridge::ExtractPair(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return null;
    local open = text.find("[", at);
    if (open == null) return null;
    local close = text.find("]", open);
    if (close == null) return null;
    local body = text.slice(open + 1, close);
    local comma = body.find(",");
    if (comma == null) return null;
    return [
        body.slice(0, comma).tointeger(),
        body.slice(comma + 1).tointeger()
    ];
}

/* Savegame hooks. The bridge keeps no state worth persisting -- the benchmark's
 * own checkpoint is authoritative -- so these are intentionally minimal. */
function OpenTTDBenchBridge::Save() { return { version = 1 }; }
function OpenTTDBenchBridge::Load(version, data) { }
